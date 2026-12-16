"""Demo Gradio untuk Hugging Face Spaces. Logikanya ada di core.py."""
from datetime import date

import gradio as gr

from core import demo_fn

demo = gr.Interface(
    fn=demo_fn,
    inputs=[gr.Image(type="numpy", label="Foto kendaraan"),
            gr.Textbox(value=date.today().isoformat(), label="Tanggal cek ganjil-genap (YYYY-MM-DD)")],
    outputs=[gr.Image(label="Hasil deteksi"), gr.Dataframe(label="Detail plat")],
    title="Pembaca Plat Nomor Indonesia",
    description=("Deteksi plat, baca nomor, asal wilayah, warna, kategori EV/ICE, dan cek ganjil-genap. "
                 "Wilayah ditebak dari tabel kode seri (sumber sekunder) dan aturan ganjil-genap disederhanakan, "
                 "jadi hasilnya bukan informasi resmi."),
    flagging_mode="never",
)

if __name__ == "__main__":
    demo.launch()
