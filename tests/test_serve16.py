"""REST on a real ephemeral 127.0.0.1 port. All fixtures and tokens are local."""
import argparse
from contextlib import contextmanager, redirect_stdout
from copy import deepcopy
from hashlib import sha256
from http.client import HTTPConnection, HTTPResponse
from io import StringIO
import json
import os
from pathlib import Path
import secrets
import shutil
import socket
import subprocess
import sys
import tempfile
from threading import Event, Thread
import unittest
from unittest.mock import patch

from aim_lang.records.extensions import compile_pair
from aim_lang.tools.serve import Handler, Settings, Server, command, register

ROOT = Path(__file__).resolve().parents[1]
DEMO = ROOT/"demos"/"serwer16"
CONF = DEMO/"aim-server.json"
BASE = json.loads(CONF.read_text("utf8"))
ENV = BASE["bearer_env"]
TOKEN = secrets.token_hex(32)
AUTH = "Bearer "+TOKEN
RUN = "/v1/models/licznik/run"
SCHEMA = "/v1/models/licznik/schema"
HEALTH = "/v1/health"
EXAMPLE = BASE["models"][0]["example"]


@contextmanager
def local_server(settings):
    with patch.dict(os.environ, {ENV:TOKEN}), Server(settings) as server:
        thread = Thread(target=server.serve_forever,args=(.01,),daemon=True)
        thread.start()
        try:
            yield server
        finally:
            server.shutdown()
            thread.join(3)
            assert not thread.is_alive()


def api(server, method="GET", path=HEALTH, data=None, *, auth=AUTH, headers=None):
    connection = HTTPConnection(*server.server_address,timeout=4)
    h = {}
    if auth is not None:
        h["Authorization"]=auth
    if data is not None:
        h["Content-Type"]="application/json"
        data = data if isinstance(data,bytes) else json.dumps(data).encode()
    h.update(headers or {})
    try:
        connection.request(method,path,body=data,headers=h)
        response = connection.getresponse()
        payload = response.read()
        assert TOKEN.encode() not in payload
        assert response.getheader("Cache-Control")=="no-store"
        assert not response.getheader("Access-Control-Allow-Origin")
        return response.status,json.loads(payload)
    finally:
        connection.close()


def raw_head(server, extra=b"", method="POST", path=RUN):
    return (f"{method} {path} HTTP/1.1\r\nHost: 127.0.0.1:{server.server_address[1]}\r\n"
            f"Authorization: {AUTH}\r\nContent-Type: application/json\r\n").encode()+extra+b"\r\n"


def response_code(sock):
    with HTTPResponse(sock) as response:
        response.begin()
        response.read()
        return response.status


def raw_status(server, request):
    with socket.create_connection(server.server_address, timeout=4) as sock:
        sock.sendall(request)
        sock.shutdown(socket.SHUT_WR)
        return response_code(sock)


class Project(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        for ext in (".aim",".safetensors",".onnx"):
            shutil.copyfile(DEMO/("licznik"+ext), self.root/("licznik"+ext))
        self.path = self.root/CONF.name
        self.config = deepcopy(BASE)
        self.config["port"]=0

    def save(self):
        self.path.write_text(json.dumps(self.config),encoding="utf-8")
        return self.path

    def test_check_config_offline_and_token_required_before_bind(self):
        parser = argparse.ArgumentParser()
        register(parser.add_subparsers(dest="command", required=True))
        args = parser.parse_args(["serve","--config",str(CONF),"--check-config","--json"])
        with patch.dict(os.environ, {ENV:TOKEN}), patch.object(socket.socket,"bind",side_effect=AssertionError):
            output = StringIO()
            with redirect_stdout(output):
                self.assertEqual(command(args),0)
            report = json.loads(output.getvalue())
            self.assertTrue(report["ok"] and report["token_ready"])
            self.assertNotIn(TOKEN,output.getvalue())
            self.assertEqual(report["models"]["licznik"],BASE["models"][0]["sha256"])
            cfg = Settings(self.save())
            for value in ("","short"," " * 64,"abcd\r\n"*10):
                os.environ[ENV]=value
                with self.assertRaises(ValueError):
                    Server(cfg)

    def test_check_config_cli_accepts_local_bom(self):
        self.save()
        self.path.write_bytes(b"\xef\xbb\xbf"+self.path.read_bytes())
        proc = subprocess.run([sys.executable,"-B","-X","utf8",str(ROOT/"aim.py"),"serve",
                               "--config",str(self.path),"--check-config","--json"],
                              capture_output=True,check=True,timeout=60,env={**os.environ,ENV:TOKEN})
        self.assertTrue(json.loads(proc.stdout)["token_ready"])
        self.assertNotIn(TOKEN.encode(),proc.stdout+proc.stderr)

    def test_strict_config_limits_ids_and_paths(self):
        original = deepcopy(self.config)
        for key,bad in (("host","0.0.0.0"),("host","localhost"),("bearer_env","inline secret"),
                        ("token","secret"),("max_bytes",65537),("max_bytes",1),("max_concurrent",0),
                        ("max_concurrent",17),("timeout",False),("timeout",31),("port",80),
                        ("version",True),("models",[]),("models",original["models"]*2)):
            with self.subTest(key=key,bad=bad), self.assertRaises(ValueError):
                self.config = dict(original,**{key:bad})
                Settings(self.save())
        for key,bad in (("id","../licznik"),("source","../licznik.aim"),("source",str(DEMO/"licznik.aim")),
                        ("source","licznik.onnx"),("source","NUL.aim"),("ranges",{}),
                        ("ranges",dict(obecny=[0,16777216],poprzedni=[0,5])),
                        ("units",dict(obcy=dict(base="Wh"))),("example",{})):
            with self.subTest(key=key,bad=bad), self.assertRaises(ValueError):
                self.config = deepcopy(original)
                self.config["models"][0][key]=bad
                Settings(self.save())
        self.path.write_text('{"host":"127.0.0.1","ho\\u0073t":"elsewhere"}',encoding="utf8")
        with self.assertRaisesRegex(ValueError,"Powtórzony"):
            Settings(self.path)

    def test_reject_imports_and_effects_before_loading_dependencies(self):
        cfg = self.save()
        for prefix in ('model x from "secret.safetensors"', 'adapter x from "secret.safetensors"',
                       'import x', 'action request(x: 0..=1) reads', 'action save(x: 0..=1) changes',
                       'decide r:R'):
            src = "record R {x:u8} "+prefix+" frame r:R output 1 { emit 1 }"
            (self.root/"licznik.aim").write_text(src,encoding="utf8")
            with self.subTest(prefix=prefix), patch("aim_lang.tools.serve.Schema",side_effect=AssertionError), \
                    self.assertRaisesRegex(ValueError,"samodzielny"):
                Settings(cfg)

    def test_model_is_allowed_as_a_plain_field_name(self):
        source = "record R { model:u8 } frame r:R output 1 { emit r.model }"
        (self.root/"licznik.aim").write_text(source,encoding="utf8")
        spec = self.config["models"][0]
        spec.update(units={},ranges={"model":[0,10]},example={"model":7})
        for fmt,raw in zip(("safetensors","onnx"),compile_pair(source),strict=True):
            (self.root/("licznik."+fmt)).write_bytes(raw)
            spec["sha256"][fmt]=sha256(raw).hexdigest()
        self.assertEqual(Settings(self.save()).models["licznik"].run({"model":9})["bytes"],[9])

    def test_empty_units_allow_declared_range_and_stricter_server_limits(self):
        source = "record R { sztuki:u8 in 1..=12 } frame p:R output 1 { emit p.sztuki }"
        (self.root/"licznik.aim").write_text(source, encoding="utf8")
        spec = self.config["models"][0]
        spec.update(units={}, ranges={"sztuki":[2,10]}, example={"sztuki":7})
        for fmt,raw in zip(("safetensors","onnx"),compile_pair(source),strict=True):
            (self.root/("licznik."+fmt)).write_bytes(raw)
            spec["sha256"][fmt] = sha256(raw).hexdigest()
        model = Settings(self.save()).models["licznik"]
        self.assertEqual(model.description["properties"]["sztuki"],
                         {"type":"integer","minimum":2,"maximum":10})
        for n in (2, 10):
            self.assertEqual(model.run({"sztuki":n})["bytes"], [n])
        for n in (1, 11):
            with self.assertRaises(ValueError):
                model.run({"sztuki":n})
        for pair in ([0, 10], [2, 13]):
            spec["ranges"]["sztuki"] = pair
            with self.assertRaisesRegex(ValueError, "Zakres pola sztuki"):
                Settings(self.save())
        spec.update(units={"sztuki":{"base":"szt"}}, ranges={"sztuki":[1,12]})
        with self.assertRaisesRegex(ValueError, '"units": {}.*aim serve'):
            Settings(self.save())

    def test_scaled_field_explains_serve_limitation(self):
        source = 'record R { t:i16le scale 10 unit "°C" in -60.0..=60.0 } frame p:R output 6 { print raw(p.t) }'
        (self.root/"licznik.aim").write_text(source, encoding="utf8")
        self.config["models"][0].update(units={}, ranges={"t":[-600,600]})
        with self.assertRaisesRegex(ValueError, "aim serve.*scale"):
            Settings(self.save())

    def test_loop_in_frame_does_not_conflict_with_configured_units(self):
        from aim_lang.tools.serve import _schema
        source = "record R { masa:u8 } frame p:R output 2 { for i in 0..2 { emit p.masa } }"
        layout = _schema(source, self.root, {"masa":{"base":"g"}}, {"masa":[1,20]})
        self.assertEqual(layout.encode({"masa":{"value":15,"unit":"g"}}), bytes([15]))

    def test_changed_hash_refused_even_for_replaced_pair_with_new_hashes(self):
        original = (self.root/"licznik.aim").read_text("utf8")
        changed = compile_pair(original.replace("print stan.obecny - stan.poprzedni","print 123"))
        for ext,data in zip(("safetensors","onnx"),changed,strict=True):
            target = self.root/("licznik."+ext)
            target.write_bytes(data)
            with self.assertRaisesRegex(ValueError,"SHA-256"):
                Settings(self.save())
            self.config["models"][0]["sha256"][ext] = sha256(data).hexdigest()
        with patch("aim_lang.tools.serve.FrameProgram",side_effect=AssertionError),self.assertRaisesRegex(ValueError,"kompilacji"):
            Settings(self.save())

    def test_files_checked_on_real_requests_and_never_reloaded(self):
        with local_server(Settings(self.save())) as s:
            for path in (self.path, self.root/"licznik.aim", self.root/"licznik.safetensors", self.root/"licznik.onnx"):
                body = path.read_bytes()
                path.write_bytes(body+b" ")
                self.assertEqual(api(s,"POST",RUN,EXAMPLE),(503,dict(error="files_changed")))
                self.assertEqual(api(s)[0],503)
                self.assertEqual(api(s,"GET",SCHEMA)[0],503)
                path.write_bytes(body)
                self.assertEqual(api(s,"POST",RUN,EXAMPLE)[0],200)
            (self.root/"licznik.onnx").unlink()
            self.assertEqual(api(s,"POST",RUN,EXAMPLE)[0],503)

    def test_signed_i16le_accepts_negative_measurements_within_project_limits(self):
        source = "record R { t:i16le } frame r:R output 6 { print r.t }"
        (self.root/"termometr.aim").write_text(source,encoding="utf8")
        hashes = {}
        for fmt,raw in zip(("safetensors","onnx"),compile_pair(source),strict=True):
            (self.root/("termometr."+fmt)).write_bytes(raw)
            hashes[fmt]=sha256(raw).hexdigest()
        self.config["models"].append(dict(id="termometr",source="termometr.aim",sha256=hashes,
                                          ranges={"t":[-32768,-5]},
                                          units={"t":dict(base="dC",conversions={"C":10})},
                                          example=dict(t=dict(value=-8,unit="C"))))
        with local_server(Settings(self.save())) as s:
            path = "/v1/models/termometr/"
            self.assertEqual(api(s)[1]["models"],2)
            schema = api(s,"GET",path+"schema")[1]
            opts = [x["properties"] for x in schema["properties"]["t"]["oneOf"]]
            self.assertEqual({o["unit"]["const"]:(o["value"]["minimum"],o["value"]["maximum"])
                              for o in opts},{"dC":(-32768,-5),"C":(-3276,-1)})
            for value,unit,expected in ((-32768,"dC",-32768),(-3276,"C",-32760),(-8,"C",-80),(-5,"dC",-5)):
                code,result = api(s,"POST",path+"run",dict(t=dict(value=value,unit=unit)))
                self.assertEqual((code,bytes(result["bytes"])),(200,str(expected).encode()))
            for value in (-32769,-4,0,32767):
                self.assertEqual(api(s,"POST",path+"run",dict(t=dict(value=value,unit="dC")))[0],422)
            self.assertEqual(api(s,"POST",RUN,EXAMPLE)[0],200)

    def test_limit_is_taken_before_reading_incomplete_request(self):
        self.config.update(max_concurrent=1,timeout=1)
        event = Event()
        recv = Handler._recv
        def monitored(handler,n):
            if n==100:
                event.set()
            return recv(handler,n)
        with patch.object(Handler,"_recv",monitored),local_server(Settings(self.save())) as s:
            with socket.create_connection(s.server_address,timeout=4) as first:
                first.sendall(raw_head(s,b"Content-Length: 100\r\n")+b"{")
                self.assertTrue(event.wait(timeout=2))
                self.assertEqual(api(s),(429,dict(error="busy")))
                self.assertEqual(response_code(first),408)
            self.assertTrue(s.slots.acquire(timeout=2))
            s.slots.release()
            self.assertEqual(api(s)[0],200)


class Loopback(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        root = Path(tmp.name)
        for ext in (".aim",".safetensors",".onnx"):
            shutil.copyfile(DEMO/("licznik"+ext),root/("licznik"+ext))
        config = root/CONF.name
        config.write_text(json.dumps(dict(BASE,port=0)),encoding="utf8")
        srv = local_server(Settings(config))
        cls.s = srv.__enter__()
        cls.addClassCleanup(srv.__exit__,None,None,None)

    def test_health_schema_real_cli_and_demo_client(self):
        self.assertEqual(self.s.server_address[0],"127.0.0.1")
        self.assertEqual(api(self.s),(200,dict(status="ok",models=1)))
        status,schema = api(self.s,"GET",SCHEMA)
        self.assertEqual(status,200)
        self.assertEqual(schema["required"],["poprzedni","obecny"])
        self.assertEqual(schema["x-aim-model"],"licznik")
        self.assertEqual(schema["x-aim-sha256"],BASE["models"][0]["sha256"])
        options = [opt["properties"] for opt in schema["properties"]["obecny"]["oneOf"]]
        self.assertEqual({s["unit"]["const"]:s["value"]["maximum"] for s in options},
                         {"kWh":9999,"Wh":9999999})
        result = api(self.s,"POST",RUN,EXAMPLE)
        self.assertEqual(result,(200,dict(row=0,status=0,bytes=list(b"567"))))
        for suffix in ("safetensors","onnx"):
            args = [sys.executable,"-B","-X","utf8",str(ROOT/"aim.py"),"run",
                    str(DEMO/("licznik."+suffix)),"--bytes","80","212","18","135","214","18","--json"]
            proc = subprocess.run(args,capture_output=True,check=True,timeout=60)
            self.assertEqual(json.loads(proc.stdout),result[1])
        client = subprocess.run([sys.executable,"-B","-X","utf8",str(DEMO/"client.py"),
                                 "--port",str(self.s.server_address[1])],
                                capture_output=True,check=True,timeout=30)
        self.assertIn(b"567 Wh",client.stdout)
        self.assertNotIn(TOKEN.encode(),client.stdout+client.stderr)

    def test_auth_applies_to_every_route_including_health_and_unknown_models(self):
        for method,path in (("GET",HEALTH),("GET",SCHEMA),("POST",RUN),("POST","/v1/models/other/run")):
            for auth in (None,"Bearer bad","Basic "+TOKEN):
                with self.subTest(path=path,auth=bool(auth)):
                    self.assertEqual(api(self.s,method,path,auth=auth),(401,dict(error="unauthorized")))
        for key,value in (("Host","localhost"),("Host","elsewhere.example"),("Origin","null"),
                          ("Origin","https://elsewhere.example"),("Sec-Fetch-Site","same-origin"),
                          ("Referer","https://elsewhere.example/"),("X-Forwarded-Host","proxy")):
            self.assertEqual(api(self.s,headers={key:value})[0],403)

    def test_client_units_health_schema_and_model_refusal(self):
        def client(*args):
            return subprocess.run([sys.executable,"-B","-X","utf8",str(DEMO/"client.py"),
                                   "--port",str(self.s.server_address[1]),*args],
                                  text=True,encoding="utf8",capture_output=True,timeout=30)
        self.assertEqual(json.loads(client("--health").stdout),{"status":"ok","models":1})
        self.assertEqual(json.loads(client("--schema").stdout)["x-aim-model"],"licznik")
        self.assertIn("1000 Wh",client("--unit","kWh").stdout)
        result = client("--obecny","1","--poprzedni","2")
        self.assertEqual(result.returncode,1)
        self.assertIn("mniej",result.stderr)
        self.assertNotIn(TOKEN,result.stdout+result.stderr)

    def test_only_three_exact_routes_and_no_execution_from_json(self):
        for path in ("/v1/models/other/run","/v1/models/../run","/v1/models/licznik.aim/run",
                     "/v1/models/%2e%2e/run",RUN+"?x=1",RUN+"/",RUN+"/confirm",
                     "/v1/models/licznik/train","/v1/models/licznik/action","/v1/models/licznik/weights"):
            self.assertEqual(api(self.s,"POST",path,EXAMPLE)[0],404)
        for method,path in (("OPTIONS",RUN),("PUT",RUN),("GET",RUN),("POST",HEALTH),("POST",SCHEMA)):
            self.assertEqual(api(self.s,method,path)[0],405)
        with patch("aim_lang.tools.transport.fetch",side_effect=AssertionError):
            for value in (dict(EXAMPLE,action="run"),dict(EXAMPLE,model="licznik"),dict(EXAMPLE,url="https://e.org")):
                self.assertEqual(api(self.s,"POST",RUN,value)[0],422)

    def test_wrong_units_missing_ranges_negative_decline_and_zero(self):
        invalid = [None,True,{},[],1,dict(value=1,unit="W"),dict(value=1,unit="wh"),
                   dict(value=True,unit="Wh"),dict(value=-1,unit="Wh"),dict(value=10000,unit="kWh"),
                   dict(value=10000000,unit="Wh"),dict(value=1200,unit="kWh")]
        for item in invalid:
            data = dict(EXAMPLE,obecny=item)
            self.assertEqual(api(self.s,"POST",RUN,data)[0],422)
        for data in ({},[EXAMPLE],dict(poprzedni=EXAMPLE["poprzedni"])):
            self.assertEqual(api(self.s,"POST",RUN,data)[0],422)
        same = dict(EXAMPLE,obecny=dict(value=1234000,unit="Wh"))
        self.assertEqual(api(self.s,"POST",RUN,same)[1]["bytes"],list(b"0"))
        limit = dict(poprzedni=dict(value=0,unit="Wh"),obecny=dict(value=9999999,unit="Wh"))
        self.assertEqual(api(self.s,"POST",RUN,limit)[1]["bytes"],list(b"9999999"))

    def test_question_invalid_record_and_refusal_are_distinct(self):
        for data in ({"poprzedni":EXAMPLE["poprzedni"]},dict(EXAMPLE,obecny=dict(value=1,unit="m"))):
            self.assertEqual(api(self.s,"POST",RUN,data),(422,dict(error="question",field="obecny")))
        for x,error in ((-1,"invalid_record"),(10,"model_refusal")):
            data = dict(EXAMPLE,obecny=dict(value=x,unit="Wh"))
            self.assertEqual(api(self.s,"POST",RUN,data),(422,dict(error=error)))

    def test_json_and_transport_limits(self):
        for raw in (b"{",b"\xff",b'{"x":0,"\\u0078":1}',b'{"x":NaN}',b'{"x":2e0}',b'{"x":20.0}'):
            self.assertEqual(api(self.s,"POST",RUN,raw)[0],400)
        self.assertEqual(api(self.s,"POST",RUN,EXAMPLE,headers={"Content-Type":"text/plain"})[0],415)
        self.assertEqual(api(self.s,"POST",RUN,json.dumps(EXAMPLE).encode().ljust(4096))[0],200)
        self.assertEqual(api(self.s,"POST",RUN,b" "*4097)[0],413)
        for extra,status in ((b"",411),(b"Content-Length: -1\r\n",400),
                             (b"Content-Length: 0\r\nContent-Length: 3\r\n",400),
                             (b"Transfer-Encoding: chunked\r\n",400),(b"Content-Encoding: gzip\r\n",400),
                             (b"Host: 127.0.0.1\r\n",400),(b"authorization: any\r\n",400),
                             (b"Content-Length: 4097\r\n",413),(b"X-Test: "+b"z"*8300+b"\r\n",431)):
            with self.subTest(status=status,size=len(extra)):
                self.assertEqual(raw_status(self.s,raw_head(self.s,extra)),status)

    def test_length_mismatch_expect_and_allowed_methods(self):
        self.assertEqual(raw_status(self.s,raw_head(self.s,b"Content-Length: 3\r\n")+b"{}"),400)
        self.assertEqual(raw_status(self.s,raw_head(self.s,b"Content-Length: 1\r\n")+b"{}"),400)
        self.assertEqual(raw_status(self.s,raw_head(self.s,b"Expect: 100-continue\r\n")),417)
        self.assertEqual(api(self.s,"POST",RUN,b"\xef\xbb\xbf{}")[0],400)
        for path,method in ((RUN,"POST"),(HEALTH,"GET"),(SCHEMA,"GET")):
            with socket.create_connection(self.s.server_address,timeout=4) as sock:
                sock.sendall(raw_head(self.s,method="PUT",path=path))
                with HTTPResponse(sock) as resp:
                    resp.begin()
                    self.assertEqual((resp.status,resp.getheader("Allow")),(405,method))

    def test_every_request_checks_both_executors_before_response(self):
        model = self.s.settings.models["licznik"]
        second = model.backends[1]
        real_run = second.run
        def disagreement(batch):
            output,count,status = real_run(batch)
            output[0,-1] ^= 1  # Even an unused byte must match
            return output,count,status
        with patch.object(second,"run",disagreement):
            self.assertEqual(api(self.s,"POST",RUN,EXAMPLE),(503,dict(error="unavailable")))
        with patch.object(second,"run",side_effect=RuntimeError("secret details")):
            self.assertEqual(api(self.s,"POST",RUN,EXAMPLE),(503,dict(error="unavailable")))


if __name__=="__main__":
    unittest.main()
