import base64
import io
import json
import os
import re
from typing import Any, Dict, List, Optional

import streamlit as st
from dotenv import load_dotenv
from groq import APIStatusError, AuthenticationError, Groq, RateLimitError
from PIL import Image

load_dotenv()

st.set_page_config(
    page_title="AI Visual Concept Deconstructor",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Current Groq free-tier compatible models (as of late 2026)
VISION_MODEL = "qwen/qwen3.8-27b"
TEXT_MODELS = {
    "GPT-OSS 120B (Best quality)": "openai/gpt-oss-120b",
    "GPT-OSS 20B (Fastest)": "openai/gpt-oss-20b",
    "Qwen 3.8 27B (Multimodal)": "qwen/qwen3.8-27b",
}

FOCUS_LENSES = [
    "General Visual Analysis",
    "Graphic Design & Branding",
    "Photography & Cinematography",
    "UI/UX & Product Design",
    "Digital Art & Illustration",
]

SYSTEM_PROMPT = """You are an expert visual director, design critic, and semiotics analyst.
Your job is to deconstruct visual concepts (either from an uploaded image or a written concept description) into clear, actionable structural layers.

Always respond with ONLY a valid JSON object matching this exact schema:
{
  "title": "Short evocative title for the concept",
  "core_concept": {
    "summary": "2-3 sentence synthesis of what the visual is trying to say",
    "mood": "Primary emotional tone and atmosphere",
    "target_audience": "Who this visual speaks to most effectively",
    "key_takeaway": "Single memorable message"
  },
  "composition": {
    "focal_point": "Where the eye lands first and why",
    "layout_structure": "Grid, rule of thirds, symmetry, framing, leading lines, etc.",
    "depth_and_scale": "Foreground, midground, background, and negative space usage",
    "visual_flow": "Step-by-step path the viewer's eye follows"
  },
  "color_and_lighting": {
    "palette": [
      {"name": "Color name", "hex": "#RRGGBB", "role": "Primary / Secondary / Accent / Background"}
    ],
    "contrast_strategy": "How light/dark or hue contrast creates emphasis",
    "lighting_style": "Direction, quality (soft/hard), and temperature of light"
  },
  "style_and_craft": {
    "medium_and_style": "Art movement, photographic genre, render style, or design system",
    "textures_and_materials": "Key surface qualities and tactile cues",
    "typography_and_ui": "Type style, hierarchy, or graphic marks (or 'None prominent')"
  },
  "symbolism_and_elements": [
    {"element": "Specific object, shape, or motif", "meaning": "What it communicates or reinforces"}
  ],
  "recreation_guide": {
    "image_prompt": "A detailed, copy-ready text-to-image prompt to recreate this concept",
    "critique_improvements": [
      "Specific, actionable suggestion to strengthen the visual"
    ]
  }
}

Keep every value concise, concrete, and grounded strictly in the input. Include 3 to 5 items in palette, 3 to 5 items in symbolism_and_elements, and 2 to 4 items in critique_improvements."""


def get_api_key() -> str:
    """Resolve Groq API key from Streamlit secrets, environment, or sidebar input."""
    try:
        if "GROQ_API_KEY" in st.secrets and st.secrets["GROQ_API_KEY"]:
            return st.secrets["GROQ_API_KEY"]
    except Exception:
        pass
    return os.getenv("GROQ_API_KEY", "")


def encode_image_to_base64(uploaded_file, max_size: int = 1280, quality: int = 85) -> str:
    """Resize and JPEG-encode an uploaded image to keep API payloads lean."""
    image = Image.open(uploaded_file)
    if image.mode in ("RGBA", "P"):
        background = Image.new("RGB", image.size, (255, 255, 255))
        if image.mode == "RGBA":
            background.paste(image, mask=image.split()[3])
        else:
            background.paste(image)
        image = background
    else:
        image = image.convert("RGB")

    image.thumbnail((max_size, max_size), Image.Resampling.LANCZOS)
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=quality)
    return base64.b64encode(buffer.getvalue()).decode("utf-8")


def extract_json_object(raw_text: str) -> Dict[str, Any]:
    """Parse JSON safely, stripping markdown fences if a model wraps them."""
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start != -1 and end != -1 and end > start:
            return json.loads(cleaned[start : end + 1])
        raise


def call_groq_vision(
    api_key: str,
    base64_image: str,
    user_notes: str,
    focus_lens: str,
    temperature: float,
) -> Dict[str, Any]:
    client = Groq(api_key=api_key)
    prompt = f"Analyze this image through the lens of: {focus_lens}."
    if user_notes.strip():
        prompt += f"\nAdditional context from user: {user_notes.strip()}"

    completion = client.chat.completions.create(
        model=VISION_MODEL,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/jpeg;base64,{base64_image}"},
                    },
                ],
            },
        ],
        temperature=temperature,
        max_completion_tokens=2048,
        response_format={"type": "json_object"},
    )
    content = completion.choices[0].message.content or "{}"
    return extract_json_object(content)


def call_groq_text(
    api_key: str,
    model_id: str,
    concept_text: str,
    focus_lens: str,
    temperature: float,
) -> Dict[str, Any]:
    client = Groq(api_key=api_key)
    prompt = (
        f"Deconstruct the following visual concept through the lens of: {focus_lens}.\n\n"
        f"Concept description:\n{concept_text.strip()}"
    )

    completion = client.chat.completions.create(
        model=model_id,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ],
        temperature=temperature,
        max_completion_tokens=2048,
        response_format={"type": "json_object"},
    )
    content = completion.choices[0].message.content or "{}"
    return extract_json_object(content)


def build_markdown_report(data: Dict[str, Any]) -> str:
    """Format the JSON deconstruction as a downloadable Markdown brief."""
    lines: List[str] = [f"# {data.get('title', 'Visual Concept Deconstruction')}", ""]

    core = data.get("core_concept", {})
    lines += [
        "## Core Concept",
        f"- **Summary:** {core.get('summary', '')}",
        f"- **Mood:** {core.get('mood', '')}",
        f"- **Target Audience:** {core.get('target_audience', '')}",
        f"- **Key Takeaway:** {core.get('key_takeaway', '')}",
        "",
    ]

    comp = data.get("composition", {})
    lines += [
        "## Composition & Hierarchy",
        f"- **Focal Point:** {comp.get('focal_point', '')}",
        f"- **Layout Structure:** {comp.get('layout_structure', '')}",
        f"- **Depth & Scale:** {comp.get('depth_and_scale', '')}",
        f"- **Visual Flow:** {comp.get('visual_flow', '')}",
        "",
    ]

    color = data.get("color_and_lighting", {})
    lines += ["## Color & Lighting"]
    for swatch in color.get("palette", []):
        lines.append(
            f"- **{swatch.get('name', 'Color')}** (`{swatch.get('hex', '')}`) — {swatch.get('role', '')}"
        )
    lines += [
        f"- **Contrast Strategy:** {color.get('contrast_strategy', '')}",
        f"- **Lighting Style:** {color.get('lighting_style', '')}",
        "",
    ]

    style = data.get("style_and_craft", {})
    lines += [
        "## Style & Craft",
        f"- **Medium & Style:** {style.get('medium_and_style', '')}",
        f"- **Textures & Materials:** {style.get('textures_and_materials', '')}",
        f"- **Typography & UI:** {style.get('typography_and_ui', '')}",
        "",
    ]

    lines += ["## Symbolism & Key Elements"]
    for item in data.get("symbolism_and_elements", []):
        lines.append(f"- **{item.get('element', '')}:** {item.get('meaning', '')}")
    lines.append("")

    rec = data.get("recreation_guide", {})
    lines += [
        "## Recreation Guide",
        f"**Image Generation Prompt:**\n> {rec.get('image_prompt', '')}",
        "",
        "**Suggested Improvements:**",
    ]
    for tip in rec.get("critique_improvements", []):
        lines.append(f"- {tip}")

    return "\n".join(lines)


def is_valid_hex(code: str) -> bool:
    return bool(re.fullmatch(r"#[0-9A-Fa-f]{6}", str(code).strip()))


def render_deconstruction(data: Dict[str, Any]) -> None:
    """Render the structured visual breakdown with swatches and export options."""
    st.subheader(data.get("title", "Deconstruction Results"))

    core = data.get("core_concept", {})
    st.markdown(f"**Summary:** {core.get('summary', 'N/A')}")

    col1, col2, col3 = st.columns(3)
    with col1:
        st.info(f"**Mood**\n\n{core.get('mood', 'N/A')}")
    with col2:
        st.info(f"**Target Audience**\n\n{core.get('target_audience', 'N/A')}")
    with col3:
        st.info(f"**Key Takeaway**\n\n{core.get('key_takeaway', 'N/A')}")

    tab_comp, tab_color, tab_style, tab_sym, tab_prompt = st.tabs(
        [
            "Composition",
            "Color & Lighting",
            "Style & Craft",
            "Symbolism",
            "Recreation Prompt",
        ]
    )

    with tab_comp:
        comp = data.get("composition", {})
        c1, c2 = st.columns(2)
        with c1:
            st.markdown(f"**Focal Point**\n\n{comp.get('focal_point', 'N/A')}")
            st.markdown(f"**Depth & Scale**\n\n{comp.get('depth_and_scale', 'N/A')}")
        with c2:
            st.markdown(f"**Layout Structure**\n\n{comp.get('layout_structure', 'N/A')}")
            st.markdown(f"**Visual Flow**\n\n{comp.get('visual_flow', 'N/A')}")

    with tab_color:
        color = data.get("color_and_lighting", {})
        palette = color.get("palette", [])
        if palette:
            cols = st.columns(len(palette))
            for col, swatch in zip(cols, palette):
                hex_code = swatch.get("hex", "#808080").strip()
                display_hex = hex_code if is_valid_hex(hex_code) else "#808080"
                with col:
                    st.markdown(
                        f"""
                        <div style="background-color:{display_hex};height:64px;border-radius:8px;border:1px solid rgba(128,128,128,0.3);margin-bottom:6px;"></div>
                        <div style="font-size:0.85rem;font-weight:600;">{swatch.get('name', 'Color')}</div>
                        <div style="font-size:0.8rem;opacity:0.8;"><code>{hex_code}</code> · {swatch.get('role', '')}</div>
                        """,
                        unsafe_allow_html=True,
                    )
            st.write("")
        st.markdown(f"**Contrast Strategy:** {color.get('contrast_strategy', 'N/A')}")
        st.markdown(f"**Lighting Style:** {color.get('lighting_style', 'N/A')}")

    with tab_style:
        style = data.get("style_and_craft", {})
        st.markdown(f"**Medium & Style:** {style.get('medium_and_style', 'N/A')}")
        st.markdown(f"**Textures & Materials:** {style.get('textures_and_materials', 'N/A')}")
        st.markdown(f"**Typography & UI:** {style.get('typography_and_ui', 'N/A')}")

    with tab_sym:
        elements = data.get("symbolism_and_elements", [])
        if elements:
            for item in elements:
                st.markdown(f"- **{item.get('element', 'Element')}:** {item.get('meaning', '')}")
        else:
            st.write("No symbolic elements returned.")

    with tab_prompt:
        rec = data.get("recreation_guide", {})
        st.markdown("**Copy-Ready Image Prompt**")
        st.code(rec.get("image_prompt", ""), language="text")
        tips = rec.get("critique_improvements", [])
        if tips:
            st.markdown("**Suggested Improvements**")
            for tip in tips:
                st.markdown(f"- {tip}")

    st.divider()
    dl1, dl2 = st.columns(2)
    with dl1:
        st.download_button(
            label="Download Markdown Brief",
            data=build_markdown_report(data),
            file_name="visual_deconstruction.md",
            mime="text/markdown",
            use_container_width=True,
        )
    with dl2:
        st.download_button(
            label="Download Raw JSON",
            data=json.dumps(data, indent=2),
            file_name="visual_deconstruction.json",
            mime="application/json",
            use_container_width=True,
        )


def handle_groq_error(exc: Exception) -> None:
    if isinstance(exc, AuthenticationError):
        st.error("Invalid Groq API key. Check your key at console.groq.com/keys and try again.")
    elif isinstance(exc, RateLimitError):
        st.error(
            "Groq free-tier rate limit reached (HTTP 429). Wait a moment and try again, "
            "or switch to a smaller model in the sidebar."
        )
    elif isinstance(exc, APIStatusError):
        st.error(f"Groq API error ({exc.status_code}): {exc.message}")
    elif isinstance(exc, json.JSONDecodeError):
        st.error("The model returned invalid JSON. Try running the analysis again.")
    else:
        st.error(f"Something went wrong: {exc}")


def main() -> None:
    st.title("AI Visual Concept Deconstructor")
    st.caption(
        "Break down any image or visual idea into composition, color, lighting, style, "
        "symbolism, and recreation prompts using Groq's free-tier API."
    )

    # Sidebar settings
    with st.sidebar:
        st.header("Configuration")
        default_key = get_api_key()
        api_key_input = st.text_input(
            "Groq API Key",
            value=default_key,
            type="password",
            help="Set GROQ_API_KEY in .streamlit/secrets.toml or paste a key from console.groq.com/keys.",
        )

        focus_lens = st.selectbox("Analysis Lens", FOCUS_LENSES, index=0)
        text_model_label = st.selectbox("Text Concept Model", list(TEXT_MODELS.keys()), index=0)
        temperature = st.slider(
            "Creativity (Temperature)",
            min_value=0.1,
            max_value=1.0,
            value=0.4,
            step=0.1,
        )

        st.divider()
        st.markdown(
            f"**Models used (Groq Free Tier)**\n"
            f"- Image Vision: `{VISION_MODEL}`\n"
            f"- Text Concept: `{TEXT_MODELS[text_model_label]}`\n\n"
            "Get a free API key at [console.groq.com](https://console.groq.com/keys)."
        )

    mode_image, mode_text = st.tabs(["Deconstruct an Image", "Deconstruct a Text Concept"])

    with mode_image:
        uploaded_file = st.file_uploader(
            "Upload an image (JPG, PNG, or WEBP)",
            type=["jpg", "jpeg", "png", "webp"],
        )
        user_notes = st.text_area(
            "Optional context or specific question",
            placeholder="e.g., This is a hero banner for a fintech app—focus on trust cues and visual hierarchy.",
            height=80,
        )

        if uploaded_file is not None:
            st.image(uploaded_file, caption="Uploaded Visual", use_container_width=True)

        if st.button("Deconstruct Image", type="primary", disabled=uploaded_file is None):
            if not api_key_input.strip():
                st.warning("Please enter your Groq API key in the sidebar.")
            else:
                with st.spinner(f"Analyzing visual with {VISION_MODEL}..."):
                    try:
                        b64_img = encode_image_to_base64(uploaded_file)
                        result = call_groq_vision(
                            api_key=api_key_input.strip(),
                            base64_image=b64_img,
                            user_notes=user_notes,
                            focus_lens=focus_lens,
                            temperature=temperature,
                        )
                        st.session_state["image_result"] = result
                    except Exception as exc:
                        handle_groq_error(exc)

        if "image_result" in st.session_state:
            render_deconstruction(st.session_state["image_result"])

    with mode_text:
        concept_text = st.text_area(
            "Describe your visual concept, poster idea, scene, or UI screen",
            placeholder=(
                "e.g., A minimalist movie poster showing a lone astronaut standing on a mirror-like "
                "salt flat at twilight, reflecting a fractured Earth above, with bold condensed white typography."
            ),
            height=150,
        )

        if st.button("Deconstruct Concept", type="primary", disabled=not concept_text.strip()):
            if not api_key_input.strip():
                st.warning("Please enter your Groq API key in the sidebar.")
            else:
                selected_model = TEXT_MODELS[text_model_label]
                with st.spinner(f"Deconstructing concept with {selected_model}..."):
                    try:
                        result = call_groq_text(
                            api_key=api_key_input.strip(),
                            model_id=selected_model,
                            concept_text=concept_text,
                            focus_lens=focus_lens,
                            temperature=temperature,
                        )
                        st.session_state["text_result"] = result
                    except Exception as exc:
                        handle_groq_error(exc)

        if "text_result" in st.session_state:
            render_deconstruction(st.session_state["text_result"])


if __name__ == "__main__":
    main()