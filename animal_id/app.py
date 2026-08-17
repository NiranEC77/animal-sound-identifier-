"""Optional local upload UI (pip install -e '.[ui]')."""

from __future__ import annotations

from animal_id.identify import format_identification
from animal_id.pipeline import identify_file


def launch(port: int = 7860, device: str | None = None, model_id: str | None = None) -> None:
    try:
        import gradio as gr
    except ImportError as exc:
        raise SystemExit(
            "The web UI needs Gradio. Install it with:\n  pip install -e '.[ui]'"
        ) from exc

    def predict(audio_path: str | None) -> str:
        if not audio_path:
            return "Upload or record a clip first."
        result = identify_file(audio_path, device=device, model_id=model_id)
        return format_identification(result)

    demo = gr.Interface(
        fn=predict,
        inputs=gr.Audio(type="filepath", label="Animal sound"),
        outputs=gr.Textbox(label="Identification", lines=16),
        title="Animal sound identifier",
        description=(
            "Drop a wav/mp3 clip. A small AudioSet model (~87M parameters) "
            "runs locally and names the animal."
        ),
    )
    demo.launch(server_name="0.0.0.0", server_port=port)


if __name__ == "__main__":
    launch()
