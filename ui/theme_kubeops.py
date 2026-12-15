import gradio as gr

THEME = gr.themes.Base(
    primary_hue=gr.themes.colors.indigo,
    secondary_hue=gr.themes.colors.violet,
    neutral_hue=gr.themes.colors.slate,
    radius_size=gr.themes.sizes.radius_lg,
    font=[gr.themes.GoogleFont("Inter"), "system-ui", "sans-serif"],
    font_mono=[gr.themes.GoogleFont("JetBrains Mono"), "monospace"],
).set(
    body_background_fill="#fafbff",
    button_primary_background_fill="linear-gradient(135deg,#6366f1,#8b5cf6)",
    button_primary_background_fill_hover="linear-gradient(135deg,#4f46e5,#7c3aed)",
    button_primary_text_color="#ffffff",
    button_primary_border_color="transparent",
)

CSS = """
:root {
  --kv-bg: #fafbff; --kv-card: #ffffff; --kv-border: #e7e9f6; --kv-text: #0f1226; --kv-muted: #667085;
  --kv-a1: #6366f1; --kv-a2: #8b5cf6; --kv-a3: #06b6d4; --kv-soft: #eef0ff;
  --kv-shadow: 0 1px 2px rgba(16,24,64,.05), 0 8px 24px -8px rgba(99,102,241,.18);
}
.dark {
  --kv-bg: #0b0d1c; --kv-card: #141731; --kv-border: #262a4d; --kv-text: #eef0ff; --kv-muted: #9aa3c7;
  --kv-soft: #1b1f45; --kv-shadow: 0 1px 2px rgba(0,0,0,.4), 0 8px 24px -8px rgba(99,102,241,.25);
}
body, .gradio-container {
  background:
    radial-gradient(900px 420px at 8% -8%, rgba(99,102,241,.16), transparent 60%),
    radial-gradient(700px 380px at 96% 0%, rgba(6,182,212,.13), transparent 60%),
    var(--kv-bg) !important;
  color: var(--kv-text);
}
.gradio-container {max-width: 1320px !important; margin: auto; letter-spacing: -0.005em;}
.gradio-container .block {background: transparent !important; border: none !important; box-shadow: none !important;}
.gradio-container .block:has(table), .gradio-container .block:has(.plot-container), .gradio-container .block:has(.js-plotly-plot),
.gradio-container .block:has(textarea), .gradio-container .block:has(.dataframe) {
  background: var(--kv-card) !important; border: 1px solid var(--kv-border) !important; border-radius: 14px !important; box-shadow: var(--kv-shadow) !important;
}
h1 {font-weight: 800 !important; letter-spacing: -0.03em !important; font-size: 2rem !important; border: none !important;
  background: linear-gradient(90deg, var(--kv-a1), var(--kv-a2) 55%, var(--kv-a3)); -webkit-background-clip: text; background-clip: text; color: transparent !important;}
h2, h3 {font-weight: 700 !important; letter-spacing: -0.02em !important; color: var(--kv-text) !important;}
.prose, .prose p, .md {color: var(--kv-muted);}
/* onglets en pilules */
.gradio-container .tab-wrapper, .gradio-container .tab-container {border: none !important;}
.gradio-container .tab-container::after {display: none !important;}
button[role="tab"] {font-weight: 600 !important; font-size: .92rem !important; color: var(--kv-muted) !important; border: none !important;
  border-radius: 999px !important; padding: 8px 16px !important; background: transparent !important; transition: all .15s;}
button[role="tab"]:hover {background: var(--kv-soft) !important; color: var(--kv-a1) !important;}
button[role="tab"][aria-selected="true"] {background: linear-gradient(135deg,var(--kv-a1),var(--kv-a2)) !important; color: #fff !important;
  box-shadow: 0 4px 14px rgba(99,102,241,.35);}
/* boutons (ecrase l'orange de la v7) */
button.primary, .gradio-container button.primary {background: linear-gradient(135deg,#6366f1,#8b5cf6) !important; color: #fff !important; border: none !important;
  font-weight: 600 !important; border-radius: 10px !important; box-shadow: 0 4px 14px rgba(99,102,241,.35) !important; transition: transform .12s, box-shadow .12s;}
button.primary:hover {transform: translateY(-1px); box-shadow: 0 8px 22px rgba(99,102,241,.45) !important;}
button.secondary {border-radius: 10px !important; border: 1px solid var(--kv-border) !important; background: var(--kv-card) !important; font-weight: 500 !important;}
/* champs */
input, textarea, select, .wrap {border-radius: 10px !important;}
input:focus, textarea:focus {border-color: var(--kv-a1) !important; box-shadow: 0 0 0 3px rgba(99,102,241,.18) !important;}
input[type="radio"]:checked, input[type="checkbox"]:checked {background-color: var(--kv-a1) !important; border-color: var(--kv-a1) !important;}
input[type="range"] {accent-color: #6366f1;}
table {font-size: .88rem;}
th {background: var(--kv-soft) !important; color: var(--kv-text) !important; font-weight: 600 !important;}
footer {display: none !important;}
"""
