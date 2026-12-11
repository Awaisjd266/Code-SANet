"""Local Streamlit interface; inference only, using recorded images/video."""

import io
import json
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
import streamlit as st
from PIL import Image

from sanet.inference import Predictor, infer_file

st.set_page_config(page_title="SA-Net lane perception", layout="wide")
st.title("SA-Net lane perception")
st.caption("Offline research and recorded-data evaluation. Predictions do not control a vehicle.")
default_checkpoint = "../runs/synthetic-smoke/best.pt"
selection_paths = [
    Path("../runs/culane-resolution-check/selected.json"),
    Path("../runs/culane-pilot-balanced/selected.json"),
]
for selection_path in selection_paths:
    if not selection_path.is_file():
        continue
    try:
        selected = json.loads(selection_path.read_text(encoding="utf-8"))
        candidate = selection_path.parent / selected["checkpoint"]
        if candidate.is_file():
            default_checkpoint = str(candidate)
            break
    except (OSError, ValueError, KeyError):
        st.sidebar.warning("Could not read the local development-checkpoint selection")
checkpoint = st.sidebar.text_input("Local checkpoint", default_checkpoint)
device = st.sidebar.selectbox("Device", ["cpu", "cuda"])
threshold = st.sidebar.slider("Confidence threshold", 0.05, 0.95, 0.5, 0.05)
uploaded = st.file_uploader("Recorded image or video", type=["png", "jpg", "jpeg", "mp4", "avi"])
calibration_file = st.file_uploader("Optional calibration JSON", type=["json"])
cloud_file = st.file_uploader("Optional synchronized ego-frame LiDAR (image only)", type=["npy"])
use_fixture = st.checkbox("Use the generated synthetic demonstration image")


@st.cache_resource
def load_predictor(path, device_name, modified):
    return Predictor(path, device_name)


if st.button("Run offline inference", type="primary"):
    try:
        path = Path(checkpoint)
        predictor = load_predictor(str(path.resolve()), device, path.stat().st_mtime_ns)
        task_label = (
            "Calibrated 3D and image lanes"
            if predictor.cfg.get("metric_3d")
            else "Image lanes only"
        )
        st.caption(
            f"{task_label}; completed checkpoint epoch {predictor.payload.get('epoch', -1) + 1}. Research validation is incomplete."
        )
        calibration = json.loads(calibration_file.getvalue()) if calibration_file else None
        points = (
            np.load(io.BytesIO(cloud_file.getvalue()), allow_pickle=False) if cloud_file else None
        )
        if use_fixture:
            input_path = Path("../data/synthetic/synthetic_6.png")
            image = Image.open(input_path)
        elif uploaded and Path(uploaded.name).suffix.lower() in [".mp4", ".avi"]:
            output = Path("../runs/ui-video")
            output.mkdir(parents=True, exist_ok=True)
            input_path = output / ("input" + Path(uploaded.name).suffix.lower())
            input_path.write_bytes(uploaded.getvalue())
            result = infer_file(predictor, input_path, output, threshold, calibration, points)
            st.json(result)
            st.video(str(output / "annotated.mp4"))
            st.stop()
        elif uploaded:
            image = Image.open(io.BytesIO(uploaded.getvalue()))
        else:
            raise ValueError("Select an input or enable the synthetic demonstration")
        result, overlay = predictor.image(image, threshold, calibration, points)
        for warning in result["warnings"]:
            st.warning(warning)
        a, b, c = st.columns(3)
        a.metric("End-to-end latency", f"{result['latency_ms']:.1f} ms")
        b.metric("2D lane instances", len(result["lanes_2d"]))
        c.metric("3D lane instances", len(result["lanes_3d"]))
        st.image(overlay, caption="Actual inference overlay")
        if result["metric_3d_enabled"]:
            figure = go.Figure()
            bev = go.Figure()
            for i, lane in enumerate(result["lanes_3d"]):
                xyz = np.asarray(lane["points"])
                figure.add_trace(
                    go.Scatter3d(
                        x=xyz[:, 0],
                        y=xyz[:, 1],
                        z=xyz[:, 2],
                        mode="lines+markers",
                        name=f"Lane {i}",
                    )
                )
                bev.add_trace(go.Scatter(x=xyz[:, 1], y=xyz[:, 0], mode="lines", name=f"Lane {i}"))
            figure.update_layout(
                scene=dict(xaxis_title="Forward (m)", yaxis_title="Left (m)", zaxis_title="Up (m)")
            )
            bev.update_layout(xaxis_title="Left (m)", yaxis_title="Forward (m)")
            st.plotly_chart(bev)
            st.plotly_chart(figure)
            st.caption("Predicted variance is uncalibrated; no coverage claim is made.")
        st.download_button(
            "Download prediction JSON",
            json.dumps(result, indent=2),
            "prediction.json",
            "application/json",
        )
        stream = io.StringIO()
        stream.write("task,lane,point,a,b,c,confidence\n")
        for task in ["lanes_2d", "lanes_3d"]:
            for lane_id, lane in enumerate(result[task]):
                for i, p in enumerate(lane["points"]):
                    coordinates = [*p] + ([""] if len(p) == 2 else [])
                    stream.write(
                        ",".join(map(str, [task, lane_id, i, *coordinates, lane["confidence"]]))
                        + "\n"
                    )
        st.download_button(
            "Download prediction CSV", stream.getvalue(), "prediction.csv", "text/csv"
        )
        png = io.BytesIO()
        overlay.save(png, format="PNG")
        st.download_button("Download annotated image", png.getvalue(), "annotated.png", "image/png")
        st.json(result)
    except (OSError, ValueError, KeyError, RuntimeError) as exc:
        st.error(str(exc))
