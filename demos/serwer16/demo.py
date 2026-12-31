"""Jednorazowy lokalny pokaz. Oba procesy otrzymują ten sam losowy token."""
import os
from pathlib import Path
import secrets
import subprocess
import sys
from threading import Thread

HERE = Path(__file__).resolve().parent
if __name__ == "__main__":
    sys.path.insert(0,str(HERE.parents[1]))
    from aim_lang.tools.serve import Server, Settings

    try:
        cfg = Settings(HERE/"aim-server.json")
        if cfg.bearer_env != "AIM_SERVER_TOKEN":
            raise ValueError("Przywróć przykładową zmienną AIM_SERVER_TOKEN.")
        os.environ[cfg.bearer_env] = secrets.token_hex(32)
        with Server(cfg) as server:
            port = server.server_address[1]
            print(f"Sprawdzono obie wagi. Otwieram 127.0.0.1:{port} na czas jednej próby.",flush=True)
            worker = Thread(target=server.serve_forever,args=(.05,),daemon=True)
            worker.start()
            try:
                child = subprocess.run([sys.executable,"-X","utf8",str(HERE/"client.py"),"--port",str(port)])
            finally:
                server.shutdown()
                worker.join()
        print("Serwer zamknięty.")
        raise SystemExit(child.returncode)
    except (ValueError,OSError) as exc:
        raise SystemExit(f"Nie udało się wykonać demonstracji. {exc}") from None
