"""Bot reply templates (Bahasa Indonesia).

Template-based NLG keeps replies predictable and testable. An optional LLM
"rewriter" can be added later on top of these texts without changing logic.
"""

GREETING = (
    "Halo Kak {name}, saya asisten virtual IndiHome. Ceritakan kendala internet Kakak, "
    "misalnya 'internet mati dari pagi' atau 'wifi lemot banget'."
)

CLARIFY = (
    "Maaf Kak, saya belum yakin dengan kendalanya. Kendala mana yang paling sesuai?"
)
CLARIFY_OPTIONS = [
    "Internet mati total",
    "Internet lambat",
    "Koneksi putus-putus",
    "Masalah modem/perangkat",
    "Lainnya",
]

OUT_OF_SCOPE = (
    "Untuk urusan tagihan, pasang baru, atau perubahan paket, silakan hubungi Call Center 188 "
    "atau gunakan aplikasi myIndiHome ya Kak. Saya khusus membantu gangguan teknis internet."
)

INTENT_ACK = {
    "NO_INTERNET": "Baik Kak, sepertinya internet Kakak mati total.",
    "INTERNET_LAMBAT": "Baik Kak, sepertinya internet Kakak sedang lambat.",
    "KONEKSI_TIDAK_STABIL": "Baik Kak, sepertinya koneksi Kakak sering putus-putus.",
    "GANGGUAN_PERANGKAT": "Baik Kak, sepertinya ada kendala pada perangkat (modem/WiFi/STB).",
}

STEP = "Langkah {n}: {instruction}\n\nApakah kendalanya sudah teratasi?"
STEP_QUICK_REPLIES = ["Sudah normal", "Belum, masih bermasalah"]

LINE_FAULT = (
    "Kami mendeteksi gangguan pada jaringan Kakak ({reasons}). Kendala ini perlu ditangani teknisi, "
    "jadi tidak perlu dicoba sendiri."
)
SUSPECT_NOTE = "Parameter jaringan Kakak terlihat tidak biasa, kami coba satu langkah dulu ya."

ESCALATED = (
    "Tiket gangguan {ticket_no} sudah dibuat dengan prioritas {priority}. "
    "{technician_line} Kakak akan mendapat kabar pada setiap perubahan status."
)
TECH_ASSIGNED = "Teknisi {name} ({area}) sudah ditugaskan."
TECH_PENDING = "Teknisi akan segera ditugaskan."

ALREADY_ESCALATED = (
    "Keluhan Kakak sudah tercatat di tiket {ticket_no} dengan status {status}. "
    "Mohon ditunggu ya Kak, teknisi kami sedang memproses."
)

RESOLVED = "Syukurlah, kendalanya sudah teratasi. Ada lagi yang bisa saya bantu, Kak?"
GOODBYE = "Sama-sama Kak, terima kasih sudah menghubungi IndiHome."
ASK_YES_NO = "Mohon konfirmasi ya Kak, apakah kendalanya sudah teratasi?"

MASS_OUTAGE = (
    "Saat ini terdeteksi gangguan jaringan berskala luas pada layanan Telkom ({detail}). "
    "Tim kami sedang menangani, jadi Kakak tidak perlu membuat laporan terpisah. Mohon maaf atas ketidaknyamanannya."
)
