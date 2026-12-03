import { useRef, useState, useEffect } from "react";
import { Upload, Video, Gauge, Route, Ruler, Square } from "lucide-react";

const API = (import.meta.env.VITE_API || "http://localhost:8000").replace(/\/+$/, "");
const WS = API.replace(/^http/, "ws") + "/ws/stream";
const NEAR_M = 8; // objects closer than this are highlighted
const MAX_MB = 10;
const SEND_MS = 150; // minimum gap between live frames

const fmtDist = (d) => (d == null ? "–" : d + " m");

export default function App() {
  const [tab, setTab] = useState("image");
  const [res, setRes] = useState(null);
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState("");
  const [opts, setOpts] = useState({ lanes: true, depth: true, conf: 0.35 });
  const [bench, setBench] = useState([]);
  const [live, setLive] = useState(false);
  const [dragging, setDragging] = useState(false);
  const video = useRef();
  const ws = useRef();
  const timer = useRef();
  const waiting = useRef(false); // a live frame is being processed by the backend

  useEffect(() => {
    fetch(API + "/api/benchmark")
      .then((r) => r.json())
      .then((d) => setBench(d.results || []))
      .catch(() => {});
    return stopLive; // release camera/socket if the page unmounts
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  async function upload(file) {
    if (!file) return;
    if (!file.type.startsWith("image/")) return setErr("Please choose an image file (JPEG or PNG).");
    if (file.size > MAX_MB * 1024 * 1024) return setErr(`The image is larger than ${MAX_MB} MB.`);

    setBusy(true);
    setErr("");
    const fd = new FormData();
    fd.append("file", file);
    fd.append("lanes", opts.lanes);
    fd.append("depth", opts.depth);
    fd.append("conf", opts.conf);

    let r;
    try {
      r = await fetch(API + "/api/perceive", { method: "POST", body: fd });
    } catch {
      setErr(`Can't reach the backend at ${API}. Start it with: uvicorn app.main:app --port 8000`);
      setBusy(false);
      return;
    }
    try {
      if (!r.ok) {
        const body = await r.json().catch(() => ({}));
        const detail = typeof body.detail === "string" ? body.detail : r.statusText;
        throw new Error(detail || `Request failed (${r.status})`);
      }
      setRes(await r.json());
    } catch (e) {
      setErr(e.message);
    }
    setBusy(false);
  }

  async function startLive() {
    setErr("");
    setRes(null);
    let stream;
    try {
      stream = await navigator.mediaDevices.getUserMedia({ video: { width: 640, height: 360 } });
    } catch {
      setErr("Camera access was blocked or no camera was found.");
      return;
    }
    video.current.srcObject = stream;
    await video.current.play();

    const socket = new WebSocket(WS);
    ws.current = socket;
    socket.onmessage = (e) => {
      waiting.current = false;
      const msg = JSON.parse(e.data);
      if (msg.error) setErr(msg.error);
      else setRes(msg);
    };
    socket.onerror = () => setErr(`Live stream failed. Is the backend running at ${API}?`);
    socket.onclose = () => stopLive();

    const canvas = document.createElement("canvas");
    canvas.width = 640;
    canvas.height = 360;
    timer.current = setInterval(() => {
      // Send a new frame only after the previous one came back: no backlog.
      if (socket.readyState !== 1 || waiting.current) return;
      canvas.getContext("2d").drawImage(video.current, 0, 0, 640, 360);
      waiting.current = true;
      canvas.toBlob((b) => (b ? socket.send(b) : (waiting.current = false)), "image/jpeg", 0.7);
    }, SEND_MS);
    setLive(true);
  }

  function stopLive() {
    clearInterval(timer.current);
    const socket = ws.current;
    if (socket) {
      socket.onclose = null;
      socket.close();
      ws.current = null;
    }
    waiting.current = false;
    video.current?.srcObject?.getTracks().forEach((t) => t.stop());
    if (video.current) video.current.srcObject = null;
    setLive(false);
  }

  function switchTab(next) {
    if (next === tab) return;
    stopLive();
    setRes(null);
    setErr("");
    setTab(next);
  }

  function onDrop(e) {
    e.preventDefault();
    setDragging(false);
    upload(e.dataTransfer.files?.[0]);
  }

  const objs = res?.objects || [];
  const dists = objs.map((o) => o.distance_m).filter((d) => d != null);
  const nearest = dists.length ? Math.min(...dists) : null;
  const maxFps = Math.max(...bench.map((x) => x.fps), 1);

  return (
    <div className="app">
      <header>
        <h1>Perception Console</h1>
        <nav aria-label="Input source">
          <button className={tab === "image" ? "on" : ""} onClick={() => switchTab("image")}>
            <Upload size={16} /> Image
          </button>
          <button className={tab === "live" ? "on" : ""} onClick={() => switchTab("live")}>
            <Video size={16} /> Live camera
          </button>
        </nav>
      </header>

      <p className="note">
        Research prototype. Distances are rough monocular estimates and must not be used for driving decisions.
      </p>

      <main>
        <section className="stage">
          {tab === "image" ? (
            <label
              className={"drop" + (dragging ? " drag" : "")}
              onDragOver={(e) => { e.preventDefault(); setDragging(true); }}
              onDragLeave={() => setDragging(false)}
              onDrop={onDrop}
            >
              <input
                type="file"
                accept="image/*"
                hidden
                onChange={(e) => { upload(e.target.files[0]); e.target.value = ""; }}
              />
              {res ? (
                <img src={res.image} alt="Annotated driving frame" />
              ) : (
                <div className="empty">
                  <Upload size={28} />
                  <p>Drop a driving frame here, or click to choose one.</p>
                </div>
              )}
              {busy && <div className="busy" role="status">Running pipeline… (the first run loads the models)</div>}
            </label>
          ) : (
            <div className="drop">
              <video ref={video} muted playsInline hidden={!(live && !res)} />
              {live && res && <img src={res.image} alt="Live annotated feed" />}
              {!live && (
                <div className="empty">
                  <Video size={28} />
                  <p>Stream your camera, or pipe CARLA frames to the same socket.</p>
                </div>
              )}
              <button className="primary" onClick={live ? stopLive : startLive}>
                {live ? <><Square size={14} /> Stop</> : "Start stream"}
              </button>
            </div>
          )}
          {err && <p className="error" role="alert">{err}</p>}
        </section>

        <aside>
          <div className="stats">
            <Stat icon={<Gauge size={16} />} label="FPS" value={res?.fps ?? "–"} />
            <Stat icon={<Gauge size={16} />} label="Latency" value={res ? res.latency_ms + " ms" : "–"} />
            <Stat icon={<Ruler size={16} />} label="Nearest" value={fmtDist(nearest)} warn={nearest != null && nearest < NEAR_M} />
            <Stat icon={<Route size={16} />} label="Lanes" value={res ? res.lanes.length : "–"} />
          </div>

          <div className="card">
            <h2>Pipeline</h2>
            <label className="row">
              <input type="checkbox" checked={opts.lanes} onChange={(e) => setOpts({ ...opts, lanes: e.target.checked })} />
              Lane detection
            </label>
            <label className="row">
              <input type="checkbox" checked={opts.depth} onChange={(e) => setOpts({ ...opts, depth: e.target.checked })} />
              Depth (MiDaS)
            </label>
            <label className="row col">
              Confidence {opts.conf.toFixed(2)}
              <input type="range" min="0.1" max="0.9" step="0.05" value={opts.conf}
                onChange={(e) => setOpts({ ...opts, conf: +e.target.value })} />
            </label>
            {tab === "live" && <p className="muted">Live mode always uses the default settings.</p>}
            {res && opts.depth && !res.depth_used && objs.length > 0 && (
              <p className="muted">Depth model not active: distances use object size only.</p>
            )}
          </div>

          <div className="card">
            <h2>Tracked objects</h2>
            {objs.length === 0 ? (
              <p className="muted">Nothing detected yet.</p>
            ) : (
              <table>
                <thead><tr><th>ID</th><th>Class</th><th>Conf</th><th>Distance</th></tr></thead>
                <tbody>
                  {objs.map((o, i) => (
                    <tr key={i}>
                      <td>#{o.id}</td>
                      <td>{o.cls}</td>
                      <td>{o.conf}</td>
                      <td className={o.distance_m != null && o.distance_m < NEAR_M ? "warn" : ""}>{fmtDist(o.distance_m)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            )}
          </div>

          <div className="card">
            <h2>Model speed</h2>
            {bench.length === 0 ? (
              <p className="muted">Run scripts/benchmark.py to compare PyTorch, ONNX and TensorRT.</p>
            ) : (
              bench.map((b) => (
                <div key={b.model} className="bar">
                  <span title={b.model}>{b.model}</span>
                  <div><i style={{ width: Math.min((b.fps / maxFps) * 100, 100) + "%" }} /></div>
                  <b>{b.fps} FPS</b>
                </div>
              ))
            )}
          </div>
        </aside>
      </main>
    </div>
  );
}

const Stat = ({ icon, label, value, warn }) => (
  <div className={"stat" + (warn ? " alert" : "")}>
    <span>{icon}{label}</span>
    <strong>{value}</strong>
  </div>
);
