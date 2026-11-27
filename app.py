
import sys
from pathlib import Path

import streamlit as st
import numpy as np
import soundfile as sf
import matplotlib.pyplot as plt

# --------------------------------------------------
# PROJECT CONFIGURATION
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.pipeline import enhance_audio_file_onnx

MODEL_DIR = PROJECT_ROOT / "models" / "onnx_export_v2"
OUTPUT_DIR = PROJECT_ROOT / "demo" / "output"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

SAMPLE_RATE = 16000

# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Defence Speech Enhancement",
    page_icon="🎙️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --------------------------------------------------
# CUSTOM STYLING
# --------------------------------------------------

st.markdown("""
<style>
    .main {
        background-color: #0e1117;
    }

    .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
    }

    .hero {
        padding: 25px;
        border-radius: 15px;
        background: linear-gradient(120deg, #16213e, #1b3a5b);
        border: 1px solid #294766;
        margin-bottom: 25px;
    }

    .hero h1 {
        color: white;
        margin-bottom: 8px;
    }

    .hero p {
        color: #c5d5e5;
        font-size: 16px;
    }

    div[data-testid="stMetric"] {
        background: #18212d;
        border: 1px solid #29394b;
        padding: 15px;
        border-radius: 12px;
    }

    .section-title {
        font-size: 22px;
        font-weight: 600;
        margin-top: 20px;
        margin-bottom: 12px;
    }
</style>
""", unsafe_allow_html=True)

# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------

with st.sidebar:
    st.title("🎙️ Defence AI")

    st.caption("Speech Enhancement System")

    st.divider()

    st.subheader("System Information")

    st.write("**Model:** DeepFilterNet3")
    st.write("**Inference:** ONNX Runtime")
    st.write("**Sample Rate:** 16 kHz")
    st.write("**Processing:** Local inference")
    st.write("**Framework:** Python")

    st.divider()

    st.subheader("Model Components")

    st.write("1. Encoder")
    st.write("2. ERB Decoder")
    st.write("3. DF Decoder")
    st.write("4. Speech Reconstruction")

    st.divider()

    if MODEL_DIR.exists():
        st.success("ONNX model files detected")
    else:
        st.error("ONNX model directory missing")

    st.caption("Defence Speech Enhancement Project")

# --------------------------------------------------
# HEADER
# --------------------------------------------------

st.markdown("""
<div class="hero">
    <h1>🎙️ Defence Speech Enhancement</h1>
    <p>
        AI-powered noisy speech enhancement using DeepFilterNet3
        and ONNX Runtime.
    </p>
</div>
""", unsafe_allow_html=True)

# --------------------------------------------------
# STATUS
# --------------------------------------------------

col1, col2, col3 = st.columns(3)

with col1:
    st.metric("AI Model", "DeepFilterNet3")

with col2:
    st.metric("Inference Engine", "ONNX Runtime")

with col3:
    st.metric("Target Sample Rate", "16 kHz")

st.divider()

# --------------------------------------------------
# AUDIO UPLOAD
# --------------------------------------------------

st.header("Audio Enhancement")

st.write(
    "Upload a noisy WAV recording. The system will process it "
    "through the pretrained ONNX model and generate enhanced speech."
)

uploaded_file = st.file_uploader(
    "Upload noisy audio",
    type=["wav"],
    help="Currently supports WAV audio files."
)

# --------------------------------------------------
# AUDIO PROCESSING
# --------------------------------------------------

if uploaded_file is not None:

    input_path = OUTPUT_DIR / "web_input.wav"
    enhanced_path = OUTPUT_DIR / "web_enhanced.wav"

    # Save uploaded file
    with open(input_path, "wb") as file:
        file.write(uploaded_file.getbuffer())

    # Load original audio
    try:
        original_audio, original_sr = sf.read(
            str(input_path),
            dtype="float32"
        )

        if original_audio.size == 0:
            st.error("The uploaded audio file is empty.")
            st.stop()

        duration = len(original_audio) / original_sr

        st.subheader("Original Audio")

        st.audio(str(input_path))

        info1, info2, info3 = st.columns(3)

        with info1:
            st.metric("Duration", f"{duration:.2f} sec")

        with info2:
            st.metric("Sample Rate", f"{original_sr} Hz")

        with info3:
            st.metric(
                "Channels",
                "Stereo" if original_audio.ndim > 1 else "Mono"
            )

    except Exception as error:
        st.error(f"Could not read audio file: {error}")
        st.stop()

    st.divider()

    # --------------------------------------------------
    # ENHANCEMENT BUTTON
    # --------------------------------------------------

    if st.button(
        "🚀 Enhance Speech",
        type="primary",
        use_container_width=True
    ):

        if not MODEL_DIR.exists():
            st.error(
                f"Model directory not found: {MODEL_DIR}"
            )
            st.stop()

        try:
            with st.spinner(
                "Running DeepFilterNet3 ONNX inference..."
            ):

                enhanced_audio = enhance_audio_file_onnx(
                    str(input_path),
                    str(input_path),
                    onnx_dir=str(MODEL_DIR)
                )

                enhanced_audio = np.asarray(
                    enhanced_audio,
                    dtype=np.float32
                )

                # Save enhanced audio at pipeline output rate
                sf.write(
                    str(enhanced_path),
                    enhanced_audio,
                    SAMPLE_RATE
                )

            st.session_state["enhancement_complete"] = True
            st.success("Speech enhancement completed successfully!")

        except Exception as error:
            st.session_state["enhancement_complete"] = False
            st.error(f"Enhancement failed: {error}")

            with st.expander("Technical error details"):
                st.exception(error)

    # --------------------------------------------------
    # RESULTS
    # --------------------------------------------------

    if (
        st.session_state.get("enhancement_complete", False)
        and enhanced_path.exists()
    ):

        enhanced_audio, enhanced_sr = sf.read(
            str(enhanced_path),
            dtype="float32"
        )

        st.divider()
        st.header("Enhancement Results")

        audio_col1, audio_col2 = st.columns(2)

        with audio_col1:
            st.subheader("🔴 Before Enhancement")
            st.audio(str(input_path))

        with audio_col2:
            st.subheader("🟢 After Enhancement")
            st.audio(str(enhanced_path))

        st.divider()

        # --------------------------------------------------
        # METRICS
        # --------------------------------------------------

        enhanced_duration = len(enhanced_audio) / enhanced_sr

        metric1, metric2, metric3 = st.columns(3)

        with metric1:
            st.metric(
                "Output Sample Rate",
                f"{enhanced_sr} Hz"
            )

        with metric2:
            st.metric(
                "Output Duration",
                f"{enhanced_duration:.2f} sec"
            )

        with metric3:
            st.metric(
                "Output Channels",
                "Stereo" if enhanced_audio.ndim > 1 else "Mono"
            )

        # --------------------------------------------------
        # WAVEFORM COMPARISON
        # --------------------------------------------------

        st.subheader("Waveform Comparison")

        def mono_for_plot(audio):
            if audio.ndim > 1:
                return np.mean(audio, axis=1)
            return audio

        original_plot = mono_for_plot(original_audio)
        enhanced_plot = mono_for_plot(enhanced_audio)

        fig, axes = plt.subplots(
            2,
            1,
            figsize=(12, 6)
        )

        original_times = (
            np.arange(len(original_plot)) / original_sr
        )

        enhanced_times = (
            np.arange(len(enhanced_plot)) / enhanced_sr
        )

        axes[0].plot(
            original_times,
            original_plot,
            linewidth=0.5
        )
        axes[0].set_title("Noisy Input Audio")
        axes[0].set_ylabel("Amplitude")
        axes[0].grid(alpha=0.25)

        axes[1].plot(
            enhanced_times,
            enhanced_plot,
            linewidth=0.5
        )
        axes[1].set_title("Enhanced Output Audio")
        axes[1].set_xlabel("Time (seconds)")
        axes[1].set_ylabel("Amplitude")
        axes[1].grid(alpha=0.25)

        plt.tight_layout()

        st.pyplot(fig)
        plt.close(fig)

        # --------------------------------------------------
        # DOWNLOAD
        # --------------------------------------------------

        st.divider()

        st.subheader("Download Enhanced Audio")

        st.download_button(
            label="⬇️ Download Enhanced WAV",
            data=enhanced_path.read_bytes(),
            file_name="enhanced_speech.wav",
            mime="audio/wav",
            type="primary",
            use_container_width=True
        )

# --------------------------------------------------
# MODEL ARCHITECTURE
# --------------------------------------------------

st.divider()

with st.expander("View Model Architecture"):

    st.markdown("""
    ```text
             Noisy Audio Input
                    |
                    v
             Audio Preprocessing
                    |
                    v
             DeepFilterNet3 ONNX
                    |
             +------+------+
             |             |
             v             v
          Encoder      Feature Extraction
             |             |
             v             v
          ERB Decoder   DF Decoder
             |             |
             +------+------+
                    |
                    v
             Speech Reconstruction
                    |
                    v
             Enhanced Audio Output
    ```
    """)

    st.write(
        "The pretrained DeepFilterNet3 model processes noisy "
        "audio and reconstructs a cleaner speech signal."
    )

# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.divider()

st.caption(
    "Defence Speech Enhancement | DeepFilterNet3 | "
    "ONNX Runtime | Local Demonstration"
)
