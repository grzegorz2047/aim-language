"""Public JSON transport. All addresses, TLS sockets, DNS and timeouts are simulated."""
from contextlib import ExitStack
from io import BytesIO
import os
from queue import Empty
import socket
import ssl
import unittest
from unittest.mock import patch, MagicMock

from aim_lang.tools import transport as http


URL = "https://api.example.org:443/v1/forecast?city=%C5%81%C3%B3d%C5%BA&current=temperature_2m"
BODY = '{"miasto":"Łódź"}\n'.encode()


def answer(ip):
    v6 = ":" in ip
    return (socket.AF_INET6 if v6 else socket.AF_INET,socket.SOCK_STREAM,socket.IPPROTO_TCP,"",
            (ip,443,0,0) if v6 else (ip,443))


def packet(body=BODY, *, mime="application/json; charset=utf-8", headers="", status=200):
    content_type = f"Content-Type: {mime}\r\n" if mime else ""
    return f"HTTP/1.1 {status} Status\r\n{content_type}{headers}\r\n".encode("ascii")+body


class Http16(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.dns = stack.enter_context(patch.object(http.socket,"getaddrinfo"))
        self.dns.return_value = [answer("93.184.216.34")]
        self.open = stack.enter_context(patch.object(http.socket,"socket"))
        self.tcp = self.open.return_value.__enter__.return_value
        self.context = stack.enter_context(patch.object(http.ssl,"SSLContext"))
        self.wrap = self.context.return_value.wrap_socket
        self.tls = self.wrap.return_value.__enter__.return_value
        self.tls.recv_into.side_effect = BytesIO(packet()).readinto

    def send(self,data,**limits):
        self.tls.recv_into.side_effect = BytesIO(data).readinto
        return http.fetch(URL,**limits)

    def test_validate_is_local_rejects_noncanonical_hosts_credentials_and_unsafe_targets(self):
        for url in (URL, "https://api.example.org", "HTTPS://API.Example.org:443/", "https://dane.gov.pl?x=0"):
            self.assertIsNone(http.validate_url(url))
        for bad in ("http://api.example.org/", "ftp://e.pl/", "//api.example.org", "foo",
                    "https://e.pl\nHost:x", "https://e.pl/%0D%0A", "https://e.pl/%xz", "https://e.pl/a b",
                    "https://e.pl/#", "https://u@e.pl", "https://u:p@e.pl", "https://@e.pl",
                    "https://e.pl:80", "https://e.pl:444", "https://e.pl:0443", "https://e.pl:",
                    "https://e.pl\\@other.net", "https://e.pl/"+("x"*8192),
                    "https://e.pl/?api_key=SECRET", "https://e.pl/?%41ccess-TOKEN=SECRET",
                    "https://e.pl/?x=1;Authorization=SECRET", "https://e.pl/?client_secret=SECRET",
                    "https://e.pl/?x-api-key=SECRET", None, b"https://e.pl",
                    *("https://e.pl/?"+k+"=SECRET" for k in ("appid","app_key","auth_key","license-key",
                      "subscription-key","jwt","bearer","accessKeyId"))):
            with self.subTest(url=bad), self.assertRaises(ValueError) as err:
                http.fetch(bad)
            self.assertNotIn("SECRET",str(err.exception))
        for host in ("127.0.0.1","127.1","0300.0250.1.1","0x7f.0x0.0x0.0x1","2130706433",
                     "93.184.216.34","[::1]","[2606:4700:4700::1111]","localhost","sub.localhost",
                     "localhost.example.org","db.lan","router.local","host.internal","intra","e..pl",
                     ".e.pl","e.pl.","-e.pl","e-.pl","a"*64+".pl"):
            with self.subTest(host=host), self.assertRaises(ValueError):
                http.fetch("https://"+host+"/")
        self.dns.assert_not_called()
        self.open.assert_not_called()

    def test_numeric_connection_named_tls_and_no_ambient_secrets_proxy_or_redns(self):
        with patch.dict(os.environ, {"HTTPS_PROXY":"https://user:SECRET@proxy.example.org",
                                     "HTTP_PROXY":"http://127.0.0.1:8080","API_KEY":"SECRET"}):
            self.assertEqual(http.fetch(URL),BODY)
        self.dns.assert_called_once_with("api.example.org",443,type=socket.SOCK_STREAM,proto=socket.IPPROTO_TCP)
        self.tcp.connect.assert_called_once_with(("93.184.216.34",443))
        self.context.assert_called_once_with(ssl.PROTOCOL_TLS_CLIENT)
        self.context.return_value.load_default_certs.assert_called_once_with()
        self.wrap.assert_called_once_with(self.tcp,server_hostname="api.example.org")
        self.tls.sendall.assert_called_once()
        raw = self.tls.sendall.call_args.args[0]
        self.assertTrue(raw.startswith(b"GET /v1/forecast?city=%C5%81%C3%B3d%C5%BA&current=temperature_2m HTTP/1.1\r\n"))
        self.assertIn(b"\r\nHost: api.example.org\r\n",raw)
        self.assertTrue(raw.endswith(b"\r\n\r\n"))
        self.assertNotRegex(raw.lower(),b"secret|authorization|cookie|proxy|referer|api.key")
        self.assertTrue(self.tls.settimeout.called)
        self.assertTrue(self.open.return_value.__exit__.called)

    def test_any_private_or_special_dns_answer_blocks_every_address(self):
        for blocked in ("127.0.0.1","0.0.0.0","10.1.2.3","172.16.0.12","192.168.3.4",
                        "100.64.0.1","192.0.0.1","169.254.169.254","224.0.0.1","192.0.2.1",
                        "255.255.255.255","::","::1","fc00::1","fe80::1","fe80::1%1","ff02::1",
                        "::ffff:127.0.0.1","64:ff9b::a00:1","2001:db8::1","2002:7f00:1::","fec0::1"):
            with self.subTest(blocked=blocked):
                self.dns.return_value = [answer("93.184.216.34")]*10+[answer(blocked)]
                with self.assertRaises(ValueError):
                    http.fetch(URL)
        self.dns.return_value = []
        with self.assertRaises(ValueError):
            http.fetch(URL)
        self.open.assert_not_called()

    def test_connect_failure_only_falls_back_to_an_already_checked_address(self):
        self.dns.return_value = [answer("93.184.216.34"),answer("2606:4700:4700::1111")]
        self.tcp.connect.side_effect = [OSError(),None]
        self.assertEqual(http.fetch("https://api.example.org?x=1"),BODY)
        self.tcp.connect.assert_called_with(("2606:4700:4700::1111",443))
        self.assertEqual(self.dns.call_count,1)
        self.assertEqual(self.tls.sendall.call_count,1)
        self.assertTrue(self.tls.sendall.call_args.args[0].startswith(b"GET /?x=1 "))

    def test_certificate_failure_does_not_send_or_retry(self):
        self.dns.return_value = [answer("93.184.216.34"),answer("2606:4700:4700::1111")]
        self.wrap.side_effect = ssl.SSLCertVerificationError("private details")
        with self.assertRaises(ValueError) as err:
            http.fetch(URL)
        self.assertNotIn("private details",str(err.exception))
        self.assertEqual(self.tcp.connect.call_count,1)
        self.tls.sendall.assert_not_called()

    def test_redirect_is_never_followed_and_non_success_status_rejected(self):
        for number in (204,206,301,302,303,307,308,401,404,429,500):
            with self.subTest(status=number), self.assertRaisesRegex(ValueError,str(number)):
                self.send(packet(status=number,headers="Location: https://other.example.net/\r\n"))
        self.assertEqual(self.dns.call_count,11)
        self.assertEqual(self.tls.sendall.call_count,11)

    def test_content_types_chunked_and_exact_limits(self):
        for mime in ("application/json","application/geo+json","application/vnd.api+json",
                     'Application/Problem+JSON; charset="UTF-8"','application/json; odata.metadata=minimal; charset=utf-8;'):
            raw = packet(mime=mime,headers=f"Content-Length: {len(BODY)}\r\n")
            self.assertEqual(self.send(raw,max_bytes=len(BODY)),BODY)
        self.assertEqual(self.send(packet(),max_bytes=len(BODY)),BODY)
        chunked = packet(b"1\r\n{\r\n1\r\n}\r\n0\r\n\r\n",headers="Transfer-Encoding: chunked\r\n")
        self.assertEqual(self.send(chunked,max_bytes=2),b"{}")
        with self.assertRaises(ValueError):
            self.send(chunked,max_bytes=1)

    def test_malformed_oversized_ambiguous_and_non_json_responses(self):
        bad = [packet(mime=mime) for mime in (None,"text/html","text/json","application/xml",
                                               "application/jsonp","application/json; charset=latin-1")]
        bad.append(packet(body=b'8123'))
        bad.extend(packet(headers=h+"\r\n") for h in (
            "Content-Length: 65537", "Content-Length: 99", "Content-Length: -1", "Content-Length: xx",
            "Content-Type: application/json", "Content-Length: 20\r\nContent-Length: 20",
            "Content-Encoding: gzip","Transfer-Encoding: unknown",
            "Transfer-Encoding: chunked\r\nContent-Length: 20"))
        bad.extend(packet(body=b) for b in (b"",b"{",b"Infinity",b"[NaN]",b'"\xff"',b'{}{}',b" "*65537))
        bad.extend((b"not HTTP",packet(body=b"4\r\n{}",headers="Transfer-Encoding: chunked\r\n"),
                    packet(headers="X-Header: "+("A"*34000)+"\r\n")))
        for case in bad:
            with self.subTest(length=len(case)), self.assertRaises(ValueError):
                self.send(case,max_bytes=64)
        with self.assertRaisesRegex(ValueError,"limit"):
            self.send(packet(),max_bytes=len(BODY)-1)

    def test_total_deadline_includes_slow_header_bytes(self):
        clock = [0.]
        stream = BytesIO(packet())
        def slow(view):
            clock[0] += .2
            return stream.readinto(view[:1])
        self.tls.recv_into.side_effect = slow
        with patch.object(http,"monotonic",side_effect=lambda:clock[0]), self.assertRaisesRegex(ValueError,"czasu"):
            http.fetch(URL,timeout=.9)
        self.assertLess(self.tls.recv_into.call_count,10)

    def test_bad_header_structure_and_damaged_chunk_boundaries(self):
        for header in ("Bad Header: value","X-App: Before\x00Hidden", "X-App: Test\r\n continuation",
                       "X-App : foo", "Trailer: Content-Type", "Content-Encoding: identity\r\nContent-Encoding: gzip"):
            with self.subTest(header=header),self.assertRaises(ValueError):
                self.send(packet(body=b'{}',headers=header+"\r\n"))
        for chunks in (b"2\r\n{}\r\n0\r\n", b"2\r\n{}xx0\r\n\r\n", b"-1\r\n{}",
                       b"2\r\n{}\r\n0\r\nContent-Type: text/html\r\n\r\n"):
            with self.subTest(chunks=chunks),self.assertRaises(ValueError):
                self.send(packet(body=chunks,headers="Transfer-Encoding: chunked\r\n"))

    def test_no_timeout_reset_between_headers_and_body_or_between_chunks(self):
        for raw in (packet(body=b"{}",headers="Content-Length: 2\r\n"),
                    packet(body=b"1\r\n{\r\n1\r\n}\r\n0\r\n\r\n",headers="Transfer-Encoding: chunked\r\n")):
            with self.subTest(data=raw):
                clock = [0.]
                head,body = raw.split(b"\r\n\r\n",1)
                parts = iter((head+b"\r\n\r\n",body[:1],body[1:]))
                def slow(view):
                    part = next(parts,b"")
                    clock[0] += .4
                    view[:len(part)] = part
                    return len(part)
                self.tls.recv_into.side_effect = slow
                with patch.object(http,"monotonic",side_effect=lambda:clock[0]), self.assertRaisesRegex(ValueError,"czasu"):
                    http.fetch(URL,timeout=1)

    def test_dns_timeout_and_connection_errors(self):
        queue = MagicMock()
        queue.get.side_effect = Empty
        with patch.object(http,"Queue",return_value=queue),patch.object(http,"Thread"), \
                patch.object(http,"_LOOKUPS") as slots, self.assertRaisesRegex(ValueError,"czasu"):
            slots.acquire.return_value=True
            http.fetch(URL)
        self.open.assert_not_called()
        self.dns.side_effect=socket.gaierror("private details")
        with self.assertRaises(ValueError):
            http.fetch(URL)
        self.open.assert_not_called()
        self.dns.side_effect=None
        self.tcp.connect.side_effect=TimeoutError()
        with self.assertRaisesRegex(ValueError,"czasu"):
            http.fetch(URL)
        self.tls.sendall.assert_not_called()

    def test_invalid_budgets_are_local_errors(self):
        for key,values in (("timeout",(True,0,-1,None,61,float("nan"),float("inf"))),
                           ("max_bytes",(-1,True,0,1.5,1024**2+1))):
            for value in values:
                with self.assertRaises(ValueError):
                    http.fetch(URL,**{key:value})
        self.dns.assert_not_called()
        self.open.assert_not_called()


if __name__=="__main__":
    unittest.main()
