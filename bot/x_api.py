"""The four X API v2 calls the bot needs, standard library only. OAuth 1.0a user context (keys do not expire)."""
import base64, hashlib, hmac, json, os, secrets, time, urllib.error, urllib.parse, urllib.request

class RateLimited(Exception):
    def __init__(self, until): super().__init__(f"rate limited until {until}"); self.until = until
class Transient(Exception): """network trouble or 5xx: safe to retry"""
class Rejected(Exception): """4xx: retrying the same request will not help"""

q = lambda s: urllib.parse.quote(str(s), safe="-._~")

class XClient:
    def __init__(self, env=os.environ, base="https://api.x.com"):
        self.ck, self.cs, self.at, self.ats = (env[k] for k in ("X_API_KEY", "X_API_SECRET", "X_ACCESS_TOKEN", "X_ACCESS_SECRET"))
        self.base = base

    def _auth(self, method, url, params):
        o = dict(oauth_consumer_key=self.ck, oauth_nonce=secrets.token_hex(16), oauth_signature_method="HMAC-SHA1",
                 oauth_timestamp=str(int(time.time())), oauth_token=self.at, oauth_version="1.0")
        flat = "&".join(f"{a}={b}" for a, b in sorted((q(k), q(v)) for k, v in {**o, **params}.items()))
        sig = hmac.new(f"{q(self.cs)}&{q(self.ats)}".encode(), f"{method}&{q(url)}&{q(flat)}".encode(), hashlib.sha1).digest()
        o["oauth_signature"] = base64.b64encode(sig).decode()
        return "OAuth " + ", ".join(f'{k}="{q(v)}"' for k, v in o.items())

    def _call(self, method, path, params=None, body=None, key=None):
        url, params = self.base + path, params or {}
        h = {"Authorization": self._auth(method, url, params), "User-Agent": "chess-280-bot"}
        if body is not None: h["Content-Type"] = "application/json"
        if key: h["Idempotency-Key"] = key
        full = url + ("?" + "&".join(f"{q(k)}={q(v)}" for k, v in params.items()) if params else "")
        try:
            with urllib.request.urlopen(urllib.request.Request(full, json.dumps(body).encode() if body is not None else None, h, method=method), timeout=60) as r:
                return json.loads(r.read() or b"{}")
        except urllib.error.HTTPError as e:
            text = e.read().decode(errors="replace")[:500]
            if e.code == 429:
                now = time.time(); wait = [now + float(e.headers["retry-after"])] if e.headers.get("retry-after", "").isdigit() else []
                for name in ("x-rate-limit", "x-user-limit-24hour", "x-app-limit-24hour"):
                    if e.headers.get(name + "-remaining") == "0" and e.headers.get(name + "-reset"): wait.append(float(e.headers[name + "-reset"]) + 1)
                raise RateLimited(max(wait, default=now + 900)) from None
            if e.code >= 500 or e.code in (408, 409, 425): raise Transient(f"{e.code} {text}") from None
            raise Rejected(f"{method} {path}: {e.code} {text}") from None
        except (urllib.error.URLError, TimeoutError, ConnectionError) as e: raise Transient(str(e)) from None

    def replies(self, root, since=None):
        """every post in the thread newer than `since`, oldest first"""
        out, token = [], None
        while True:
            p = {"query": f"conversation_id:{root}", "max_results": 100, "post.fields": "author_id,created_at", "expansions": "author_id", "user.fields": "username"}
            if since: p["since_id"] = since
            if token: p["next_token"] = token
            r = self._call("GET", "/2/tweets/search/recent", p)
            users = {u["id"]: u["username"] for u in r.get("includes", {}).get("users", [])}
            out += [dict(id=t["id"], author=t["author_id"], name=users.get(t["author_id"], ""), text=t["text"]) for t in r.get("data", [])]
            token = r.get("meta", {}).get("next_token")
            if not token: return sorted(out, key=lambda t: int(t["id"]))

    def upload(self, png):
        return self._call("POST", "/2/media/upload", body=dict(media=base64.b64encode(png).decode(), media_category="tweet_image"))["data"]["id"]

    def post(self, text, media=None, reply_to=None, key=None):
        b = {"text": text}
        if media: b["media"] = {"media_ids": [media]}
        if reply_to: b["reply"] = {"in_reply_to_tweet_id": reply_to}
        return self._call("POST", "/2/tweets", body=b, key=key)["data"]["id"]

    def me(self): return self._call("GET", "/2/users/me")["data"]["id"]
