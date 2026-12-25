"""Open the 3D viewer in your browser.   Run:  python view.py    (Ctrl+C to stop)"""
import functools
import http.server
import webbrowser

Handler = http.server.SimpleHTTPRequestHandler
# Windows sometimes labels .js files as plain text, and browsers refuse to run those
Handler.extensions_map = {**Handler.extensions_map, ".js": "text/javascript", ".css": "text/css",
                          ".html": "text/html", ".json": "application/json", ".webp": "image/webp"}
PORT = 8000

if __name__ == "__main__":
    with http.server.ThreadingHTTPServer(("127.0.0.1", PORT), functools.partial(Handler, directory="docs")) as s:
        print(f"Viewer running at http://localhost:{PORT}  (Ctrl+C to stop)")
        webbrowser.open(f"http://localhost:{PORT}")
        try:
            s.serve_forever()
        except KeyboardInterrupt:
            print("Stopped.")
