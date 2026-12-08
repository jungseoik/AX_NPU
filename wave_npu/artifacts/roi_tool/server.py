"""ROI 그리기 도구용 정적 서버 + 저장 엔드포인트.

브라우저 다운로드는 사용자 PC 로 떨어져 서버에서 읽을 수 없다.
`POST /save` 로 받은 JSON 을 서버에 바로 저장한다.
"""
import http.server, json, os, socketserver

SAVE = os.path.abspath("../../specs/roi_tailgate_manual.json")


class H(http.server.SimpleHTTPRequestHandler):
    def do_POST(self):
        if self.path != "/save":
            return self.send_error(404)
        n = int(self.headers.get("Content-Length", 0))
        body = self.rfile.read(n)
        os.makedirs(os.path.dirname(SAVE), exist_ok=True)
        with open(SAVE, "wb") as f:
            f.write(body)
        d = json.loads(body)
        msg = f"저장 완료: {len(d)}개 장면 → {SAVE}"
        print(msg, flush=True)
        self.send_response(200)
        self.send_header("Content-Type", "text/plain; charset=utf-8")
        self.end_headers()
        self.wfile.write(msg.encode())

    def log_message(self, *a):
        pass


if __name__ == "__main__":
    socketserver.TCPServer.allow_reuse_address = True
    with socketserver.TCPServer(("0.0.0.0", 8779), H) as s:
        print("http://0.0.0.0:8779/  (POST /save → 서버 저장)", flush=True)
        s.serve_forever()
