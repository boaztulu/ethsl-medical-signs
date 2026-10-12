"""The web app must not serve anything without its token, and must not serve files outside its static folder."""
import http.client
import json
import socket
import threading
import types

import numpy as np
import pytest

from webapp import server


RECORDING = bytes(range(200))


class FakeBench:
    clips = {"7": {"rel_path": "x.mp4"}}
    video = True

    def overview(self):
        return {"value": float("nan")}

    def clip_list(self):
        return []


@pytest.fixture()
def running(tmp_path):
    (tmp_path / "x.mp4").write_bytes(RECORDING)
    server.Handler.bench, server.Handler.token = FakeBench(), "secret-token"
    server.Handler.bench.spec = types.SimpleNamespace(video_root=tmp_path)
    httpd = server.Server(("127.0.0.1", 0), server.Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield httpd.server_address[1]
    httpd.shutdown()
    httpd.server_close()


def ask(port, method, path, headers=None, body=None):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    conn.request(method, path, body=body, headers=headers or {})
    response = conn.getresponse()
    data = response.read()
    conn.close()
    return response, data


def test_nothing_is_served_without_the_token(running):
    for method, path in (("GET", "/"), ("GET", "/api/overview"), ("GET", "/api/clips"), ("GET", "/static/app.js"),
                         ("GET", "/api/clip/7/video"), ("GET", "/api/overview?token=wrong"), ("POST", "/api/predict"), ("POST", "/api/upload")):
        response, data = ask(running, method, path, body=b"{}" if method == "POST" else None)
        assert response.status == 403, (method, path)
        assert b"secret-token" not in data
    assert ask(running, "GET", "/api/health")[0].status == 200          # says only that the server is up
    assert ask(running, "GET", "/api/overview", {"Cookie": "ethsl_session=secret-tokeX"})[0].status == 403
    # text that cannot be compared as plain ASCII is refused like any other wrong token, not answered with a crash
    odd = http.client.HTTPConnection("127.0.0.1", running, timeout=10)
    odd.putrequest("GET", "/api/overview")
    odd.putheader("Cookie", "ethsl_session=secr\u00e9t".encode("latin-1"))
    odd.endheaders()
    assert odd.getresponse().status == 403
    odd.close()


def test_the_token_opens_the_page_and_becomes_a_cookie(running):
    response, data = ask(running, "GET", "/?token=secret-token&clip=12")
    # a page that sends the browser on, not a redirect: the cookie must be in place before the next request
    assert response.status == 200 and b"url=/?clip=12" in data and b"secret-token" not in data
    cookie = response.getheader("Set-Cookie")
    assert "ethsl_session=secret-token" in cookie and "HttpOnly" in cookie and "SameSite=Strict" in cookie
    response, data = ask(running, "GET", "/api/overview", {"Cookie": "ethsl_session=secret-token"})
    assert response.status == 200 and json.loads(data) == {"value": None}                 # not-a-number becomes null
    assert "default-src 'self'" in response.getheader("Content-Security-Policy")
    assert ask(running, "GET", "/", {"Cookie": "a=b; ethsl_session=secret-token"})[0].status == 200


def test_only_files_of_the_static_folder_are_served(running):
    ok = {"Cookie": "ethsl_session=secret-token"}
    assert ask(running, "GET", "/static/app.js", ok)[0].status == 200
    for path in ("/static/../server.py", "/static/%2e%2e/server.py", "/static//etc/passwd", "/static/nothing.js", "/server.py",
                 "/api/clip/unknown/video", "/api/clip/../7/video"):
        assert ask(running, "GET", path, ok)[0].status == 404, path


def test_a_recording_is_served_whole_or_in_part_for_a_known_clip_only(running):
    ok = {"Cookie": "ethsl_session=secret-token"}
    response, data = ask(running, "GET", "/api/clip/7/video", ok)
    assert response.status == 200 and data == RECORDING and response.getheader("Content-Type") == "video/mp4"
    response, data = ask(running, "GET", "/api/clip/7/video", {**ok, "Range": "bytes=10-19"})
    assert response.status == 206 and data == RECORDING[10:20] and response.getheader("Content-Range") == "bytes 10-19/200"
    response, data = ask(running, "GET", "/api/clip/7/video", {**ok, "Range": "bytes=-5"})
    assert response.status == 206 and data == RECORDING[-5:]
    assert ask(running, "GET", "/api/clip/7/video", {**ok, "Range": "bytes=500-"})[0].status == 416
    assert ask(running, "GET", "/api/clip/8/video", ok)[0].status == 404       # not a clip of the list


def test_recordings_can_be_switched_off(running, monkeypatch):
    monkeypatch.setattr(server.Handler.bench, "video", False)                  # as with --no-video
    ok = {"Cookie": "ethsl_session=secret-token"}
    assert ask(running, "GET", "/api/clip/7/video", ok)[0].status == 404       # a known clip, but video is off
    assert ask(running, "HEAD", "/api/clip/7/video", ok)[0].status == 404


def test_the_time_limit_refuses_values_that_mean_never_or_at_once():
    assert server.alarm_seconds(60) == 3600 and server.alarm_seconds(0.1) == 6
    for bad in (0, -1, float("nan"), float("inf"), 1e9):
        with pytest.raises(ValueError):
            server.alarm_seconds(bad)


def test_requests_from_another_site_are_refused(running):
    headers = {"Cookie": "ethsl_session=secret-token", "Origin": "http://elsewhere.example", "Content-Type": "application/json"}
    assert ask(running, "POST", "/api/predict", headers, b'{"model": "m", "clip": "7"}')[0].status == 403


def test_the_token_never_reaches_the_log(running, capsys):
    lines = [b"GET /?token=secret-token&clip=my clip HTTP/1.1", b"POST /api/upload?token=secret-token&models=a, b HTTP/1.1",
             b"GET /?token=secret-token HTTP/1.1", b"GET /x\x1b[2J\x9b HTTP/1.1", b"\x1b]0;x\x07GET /x HTTP/1.1"]
    for line in lines:
        with socket.create_connection(("127.0.0.1", running), timeout=10) as conn:
            conn.sendall(line + b"\r\nHost: x\r\nConnection: close\r\n\r\n")
            while conn.recv(65536):
                pass
    logged = capsys.readouterr().err
    assert len(logged.splitlines()) >= len(lines) and "secret-token" not in logged
    assert all(32 <= ord(c) < 127 or c == "\n" for c in logged)            # nothing a terminal would act on


def test_a_body_must_declare_a_sensible_length(running):
    ok = {"Cookie": "ethsl_session=secret-token", "Content-Type": "application/json"}
    for length in ("-1", "abc", str(10 ** 12)):
        conn = http.client.HTTPConnection("127.0.0.1", running, timeout=10)
        conn.putrequest("POST", "/api/upload")
        for k, v in {**ok, "Content-Length": length}.items():
            conn.putheader(k, v)
        conn.endheaders()
        assert conn.getresponse().status == 400, length
        conn.close()
    response, _ = ask(running, "POST", "/api/evaluate", ok, b'{"model": "m", "signer": "0"}')
    assert response.status == 400                                           # a signer is a number, not text


def test_saved_copies_are_described_from_their_export_records():
    fold = {"test_top1": 0.9, "stored_test_top1": 0.9, "same_prediction_share": 1.0, "largest_logit_difference": 0.0, "repeats_run": "abc"}
    stored = {"run": "abc", "seed_names": ["seed0", "seed1"]}
    exact = server.copies_summary({0: fold, 1: fold}, stored, 0)
    assert exact["exact"] and exact["of_stored_run"] and exact["saved"] == 2 and exact["accuracy"] == pytest.approx(0.9)
    drifted = server.copies_summary({0: fold, 1: {**fold, "largest_logit_difference": 2.5, "same_prediction_share": 0.97}}, stored, 0)
    assert not drifted["exact"]
    assert not server.copies_summary({0: fold}, {"run": "other", "seed_names": ["seed0"]}, 0)["of_stored_run"]
    assert not server.copies_summary({0: fold}, stored, 4)["of_stored_run"]      # the stored run has no such seed
    assert server.copies_summary({}, stored, 0) is None


def test_a_video_without_hands_is_recognised_as_such():
    nothing = {"kpts": np.zeros((5, 133, 2), np.float32), "scores": np.zeros((5, 133), np.float32), "size": np.array([640, 480])}
    assert server.hands_seen("rtmw", nothing) == 0.0
    present = np.zeros((4, 4), bool)
    assert server.hands_seen("mediapipe_holistic", {"present": present}) == 0.0
    present[:2, 3] = True
    assert server.hands_seen("mediapipe_holistic", {"present": present}) == 0.5


def test_skeleton_and_plain_helpers():
    lm = {"kpts": np.full((2, 133, 2), 960.0, np.float32), "scores": np.full((2, 133), 5.26, np.float32), "size": np.array([1920, 1080])}
    sk = server.skeleton(lm)
    assert sk["frames"] == 2 and sk["points"][0][0] == [500, 889] and sk["scores"][1][132] == 53
    assert server.plain({"a": [float("nan"), 1.5, {"b": float("nan")}]}) == {"a": [None, 1.5, {"b": None}]}
    assert np.allclose(server.softmax(np.array([[0.0, 0.0]])), 0.5)


def test_the_tunnel_program_is_refused_when_its_checksum_differs(tmp_path, monkeypatch):
    from webapp import share
    fake = tmp_path / "frpc"
    fake.write_bytes(b"not the tunnel program")
    monkeypatch.setattr(share, "FRPC", fake)
    with pytest.raises(SystemExit):
        share.tunnel_program()
