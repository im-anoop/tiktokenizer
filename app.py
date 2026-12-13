import csv
import html
import io

import streamlit as st
import tiktoken

st.set_page_config(page_title="Tiktokenizer", page_icon="🌐", layout="centered")

ENCODINGS = {
    "o200k_base": "o200k_base (GPT-4o, GPT-4.1)",
    "cl100k_base": "cl100k_base (GPT-4, GPT-3.5 Turbo)",
    "p50k_base": "p50k_base (Codex, text-davinci-003)",
    "r50k_base": "r50k_base (GPT-3)",
}
CHIP_COLORS = ["#a4c3b2", "#cce3de", "#eaf4f4"]
MAX_CHIPS = 1500  # keeps the browser responsive on long prompts

CSS = """
<style>
.flow {display:flex; flex-wrap:wrap; gap:6px; padding:16px; background:#ffffff;
       border:1px solid #cce3de; border-radius:12px; max-height:420px; overflow:auto;}
.chip {display:inline-flex; flex-direction:column; align-items:center; padding:4px 7px;
       border:1px solid #6b908055; border-radius:6px; color:#243b33;
       font-family:ui-monospace, Menlo, Consolas, monospace; font-size:14px; white-space:pre;}
.chip small {margin-top:3px; padding-top:3px; border-top:1px solid #6b9080;
             font-size:11px; color:#243b33;}
.break {flex-basis:100%; height:0;}
.table {max-height:420px; overflow:auto; background:#ffffff; border:1px solid #cce3de;
        border-radius:12px;}
.table table {width:100%; border-collapse:collapse; color:#243b33; font-size:14px;}
.table th, .table td {text-align:left; padding:6px 12px; border-bottom:1px solid #cce3de;}
.table th {background:#eaf4f4;}
</style>
"""


SAMPLE = "Tokenization breaks input into chunks. Hello, world! 👋"

# st.text_area only updates on blur or Ctrl+Enter, so this small custom
# component sends the text to Python while the user is typing.
live_text_area = st.components.v2.component(
    "live_text_area",
    html='<label for="prompt">Your prompt</label><textarea id="prompt"></textarea>',
    css="""
    label {display:block; margin-bottom:6px; font:14px sans-serif; color:#243b33;}
    textarea {box-sizing:border-box; width:100%; height:160px; padding:12px;
              resize:vertical; background:#eaf4f4; color:#243b33; font:16px sans-serif;
              border:1px solid #a4c3b2; border-radius:8px;}
    textarea:focus {outline:2px solid #6b9080; border-color:transparent;}
    """,
    js="""
    export default function ({ data, parentElement, setStateValue }) {
        const box = parentElement.querySelector("textarea");
        if (!box.dataset.ready) {
            box.value = data;
            box.dataset.ready = "yes";
        }
        box.oninput = () => {
            // While typing, send the latest text every 150 ms (no pause needed).
            if (box.timer) return;
            box.timer = setTimeout(() => {
                box.timer = null;
                setStateValue("text", box.value);
            }, 150);
        };
    }
    """,
)


@st.cache_resource
def load_encoding(name: str):
    return tiktoken.get_encoding(name)


def tokenize(enc, text: str):
    """Return (token_ids, chunks). A chunk is (text, ids, raw_bytes).

    One character (emoji, Hindi, Chinese...) can span several tokens,
    so tokens are grouped until their bytes form valid UTF-8.
    """
    ids = enc.encode_ordinary(text)
    chunks, buffer, group = [], b"", []
    for token_id, raw in zip(ids, enc.decode_tokens_bytes(ids)):
        buffer += raw
        group.append(token_id)
        try:
            piece = buffer.decode("utf-8")
        except UnicodeDecodeError:
            continue
        chunks.append((piece, group, buffer))
        buffer, group = b"", []
    if group:
        chunks.append((buffer.decode("utf-8", "replace"), group, buffer))
    return ids, chunks


def visible(piece: str) -> str:
    """Make whitespace visible and escape HTML."""
    for char, symbol in ((" ", "·"), ("\r", "␍"), ("\n", "↵"), ("\t", "⇥")):
        piece = piece.replace(char, symbol)
    return html.escape(piece)


def render_chips(chunks, show_ids: bool):
    parts = []
    for i, (piece, group, _) in enumerate(chunks[:MAX_CHIPS]):
        numbers = " + ".join(map(str, group))
        label = f"<small>{numbers}</small>" if show_ids else ""
        parts.append(
            f'<span class="chip" title="ID {numbers}" '
            f'style="background:{CHIP_COLORS[i % 3]}">{visible(piece)}{label}</span>'
        )
        if "\n" in piece:
            parts.append('<span class="break"></span>')
    st.html(f'{CSS}<div class="flow">{"".join(parts)}</div>')
    if len(chunks) > MAX_CHIPS:
        st.caption(f"Showing the first {MAX_CHIPS:,} chunks. The table has all of them.")


st.title("Tiktokenizer")
st.write("Count the tokens in your prompt and see how text turns into numbers.")

encoding_name = st.selectbox("Encoding", list(ENCODINGS), format_func=ENCODINGS.get)
text = live_text_area(
    key="prompt",
    data=SAMPLE,
    default={"text": SAMPLE},
    on_text_change=lambda: None,
).text
st.caption("Results update as you type.")

if not text:
    st.info("Type or paste a prompt above to see its tokens.")
    st.stop()

try:
    enc = load_encoding(encoding_name)
except Exception as error:
    st.error(f"Could not load {encoding_name}. Check your connection and reload. ({error})")
    st.stop()

ids, chunks = tokenize(enc, text)

col1, col2, col3, col4 = st.columns(4)
col1.metric("Tokens", f"{len(ids):,}")
col2.metric("Characters", f"{len(text):,}")
col3.metric("Words", f"{len(text.split()):,}")
col4.metric("Chars per token", f"{len(text) / len(ids):.2f}")

chunk_tab, number_tab, table_tab = st.tabs(["Chunks", "Text to numbers", "Table"])

with chunk_tab:
    st.write("Your input, broken into chunks. Hover over a chunk to see its ID.")
    render_chips(chunks, show_ids=False)
    st.caption("· space   ↵ new line   ⇥ tab")

with number_tab:
    st.write("Each chunk maps to an ID in the model's vocabulary.")
    render_chips(chunks, show_ids=True)
    st.write("This list of numbers is what the model receives:")
    st.code(str(ids), language=None, wrap_lines=True)

with table_tab:
    header = ["Chunk", "Token IDs", "UTF-8 bytes"]
    rows = [
        [repr(piece), " + ".join(map(str, group)), raw.hex(" ")]
        for piece, group, raw in chunks
    ]
    body = "".join(
        "<tr>" + "".join(f"<td>{html.escape(cell)}</td>" for cell in row) + "</tr>"
        for row in rows[:MAX_CHIPS]
    )
    head = "".join(f"<th>{name}</th>" for name in header)
    st.html(
        f'{CSS}<div class="table"><table><tr>{head}</tr>{body}</table></div>'
    )
    if len(rows) > MAX_CHIPS:
        st.caption(f"Showing the first {MAX_CHIPS:,} rows. The CSV has all of them.")

    output = io.StringIO()
    csv.writer(output).writerows([header, *rows])
    st.download_button(
        "Download CSV", output.getvalue().encode("utf-8-sig"), "tokens.csv", "text/csv"
    )
