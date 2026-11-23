"""http.server with Cache-Control: no-cache, so a reload always picks up re-exported assets and edited .js
(browsers revalidate; unchanged files come back 304). Usage: python3 serve.py [port]"""
import sys
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer


class NoCache(SimpleHTTPRequestHandler):
    def end_headers(self):
        self.send_header("Cache-Control", "no-cache")
        super().end_headers()


ThreadingHTTPServer(("0.0.0.0", int(sys.argv[1]) if len(sys.argv) > 1 else 8765), partial(NoCache, directory=".")).serve_forever()
