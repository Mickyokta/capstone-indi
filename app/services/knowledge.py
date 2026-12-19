"""Intent catalogue and self-troubleshooting steps (seed data).

Derived from the symptom codes in the IndiHome ticket export
(e.g. "Tidak Bisa Browsing - 2P / 3P Mati Total", "Bisa Browsing - Lambat",
"Intermitten / Putus-Putus", "modem rusak", "SSID tidak muncul").
Steps are stored in the database so they can be edited without retraining.
Review the wording with a Telkom technician / SOP before the final demo.
"""

INTENT_CATALOGUE: list[dict] = [
    {
        "code": "NO_INTERNET",
        "name": "Internet mati total",
        "description": "Tidak bisa browsing sama sekali, lampu LOS merah, WiFi terhubung tapi tanpa internet.",
        "needs_network_check": True,
        "default_priority": "HIGH",
        "steps": [
            "Cek lampu indikator modem (ONT). Jika lampu LOS menyala/berkedip merah, balas 'belum' agar kami teruskan ke teknisi. "
            "Jika tidak ada lampu merah, matikan modem dari tombol power atau cabut adaptornya selama 30 detik, lalu nyalakan kembali dan tunggu 2-3 menit.",
            "Pastikan kabel fiber optik (kabel kecil berwarna kuning/putih) di belakang modem tidak tertekuk, terlepas, atau terjepit, lalu coba buka internet lagi.",
            "Coba sambungkan perangkat langsung dekat modem atau gunakan kabel LAN, lalu buka beberapa situs berbeda.",
        ],
    },
    {
        "code": "INTERNET_LAMBAT",
        "name": "Internet lambat",
        "description": "Bisa browsing tapi lambat, buffering, lag, kecepatan tidak sesuai paket.",
        "needs_network_check": True,
        "default_priority": "MEDIUM",
        "steps": [
            "Restart modem: matikan selama 30 detik, lalu nyalakan kembali dan tunggu 2-3 menit.",
            "Kurangi perangkat yang terhubung dan hentikan download/streaming besar, lalu tes kecepatan di dekat modem (misalnya di speedtest atau fast.com).",
            "Jika memakai WiFi 5 GHz dan 2.4 GHz, coba pindah ke jaringan 5 GHz saat dekat modem, atau gunakan kabel LAN untuk membandingkan.",
        ],
    },
    {
        "code": "KONEKSI_TIDAK_STABIL",
        "name": "Koneksi putus-putus",
        "description": "Koneksi sering putus-sambung, intermittent, naik turun.",
        "needs_network_check": True,
        "default_priority": "MEDIUM",
        "steps": [
            "Restart modem: matikan selama 30 detik, lalu nyalakan kembali dan tunggu 2-3 menit.",
            "Pastikan modem tidak tertutup, tidak terlalu panas, dan jauh dari perangkat elektronik lain seperti microwave.",
            "Periksa kabel fiber dan adaptor modem, pastikan terpasang kencang dan tidak tertekuk.",
        ],
    },
    {
        "code": "GANGGUAN_PERANGKAT",
        "name": "Gangguan perangkat",
        "description": "Modem/ONT mati atau rusak, SSID hilang, lupa password WiFi, STB atau remote bermasalah.",
        "needs_network_check": True,
        "default_priority": "MEDIUM",
        "steps": [
            "Pastikan adaptor modem tercolok dengan benar ke stopkontak yang berfungsi dan lampu power menyala. Coba stopkontak lain jika perlu.",
            "Jika nama WiFi (SSID) tidak muncul atau lupa password, tekan tombol WLAN/WPS di modem (jika ada) atau ubah password lewat aplikasi myIndiHome.",
            "Untuk STB/remote: cabut adaptor STB 30 detik lalu nyalakan lagi, dan ganti baterai remote.",
        ],
    },
    {
        "code": "OUT_OF_SCOPE",
        "name": "Di luar cakupan",
        "description": "Tagihan, pasang baru, ubah paket, pertanyaan umum.",
        "needs_network_check": False,
        "default_priority": "LOW",
        "steps": [],
    },
]

# Jakarta Pusat kecamatan used as demo service areas (matches prepare_telemetry.AREAS).
DEMO_TECHNICIANS: list[dict] = [
    {"name": "Teknisi Gambir 1", "area": "Gambir", "phone": "0800-0000-001"},
    {"name": "Teknisi Sawah Besar 1", "area": "Sawah Besar", "phone": "0800-0000-002"},
    {"name": "Teknisi Kemayoran 1", "area": "Kemayoran", "phone": "0800-0000-003"},
    {"name": "Teknisi Senen 1", "area": "Senen", "phone": "0800-0000-004"},
    {"name": "Teknisi Cempaka Putih 1", "area": "Cempaka Putih", "phone": "0800-0000-005"},
    {"name": "Teknisi Menteng 1", "area": "Menteng", "phone": "0800-0000-006"},
    {"name": "Teknisi Tanah Abang 1", "area": "Tanah Abang", "phone": "0800-0000-007"},
    {"name": "Teknisi Johar Baru 1", "area": "Johar Baru", "phone": "0800-0000-008"},
    {"name": "Teknisi Pusat (cadangan)", "area": "Jakarta Pusat", "phone": "0800-0000-009"},
]

DEMO_CUSTOMERS: list[dict] = [
    {
        "customer_id": "1224 8891 0341",
        "service_no": "SVC-0001",
        "name": "Namira Winona",
        "package_name": "IndiHome Fiber 100 Mbps + Disney+",
        "package_speed": "100 Mbps",
        "billing_amount": 385000,
        "billing_status": "BELUM_LUNAS",
        "billing_due_date": "20 November 2026",
        "ssid_name": "IndiHome-Fiber-5G-Namira",
        "devices": [
            {"device_name": "iPhone 15 Pro (Namira)", "device_type": "smartphone", "ip_address": "192.168.1.12", "mac_address": "A4:C3:F0:8A:12:44", "band": "5GHz"},
            {"device_name": "MacBook Pro M3", "device_type": "laptop", "ip_address": "192.168.1.15", "mac_address": "3C:22:FB:41:99:10", "band": "5GHz"},
            {"device_name": "Samsung Smart TV 55\"", "device_type": "tv", "ip_address": "192.168.1.20", "mac_address": "D8:50:E6:AA:32:01", "band": "5GHz"},
            {"device_name": "iPad Air Gen 5", "device_type": "smartphone", "ip_address": "192.168.1.25", "mac_address": "F0:18:98:33:14:B2", "band": "2.4GHz"},
            {"device_name": "Xiaomi CCTV Ruang Tamu", "device_type": "generic", "ip_address": "192.168.1.30", "mac_address": "88:36:CF:7B:8E:09", "band": "2.4GHz"},
        ],
    },
    {
        "customer_id": "1224 8891 0247",
        "service_no": "SVC-0247",
        "name": "Budi Santoso (Demo LOS)",
        "package_name": "IndiHome Fiber 100 Mbps",
        "package_speed": "100 Mbps",
        "billing_amount": 350000,
        "billing_status": "LUNAS",
        "billing_due_date": "20 November 2026",
        "ssid_name": "IndiHome-5G-Budi",
        "devices": [],
    },
]
