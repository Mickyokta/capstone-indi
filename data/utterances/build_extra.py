"""Extra IndoBERT training utterances (v1): LOS / fiber cable / isolir and their look-alikes.

Written as LLM-generated data (Claude) to cover weak spots of the seed-only model.
The team must review the wording and labels before final training. These sentences are
for TRAINING only: never copy them into test_real.csv.

Label rules used here:
* Red LOS light or broken fiber/dropcore cable = NO_INTERNET (the line is down).
* Service blocked because of a late or unpaid bill (isolir) = OUT_OF_SCOPE.
* Modem, adaptor, LAN cable, STB or remote failure = GANGGUAN_PERANGKAT.

Run: python data/utterances/build_extra.py
"""

import csv
from pathlib import Path

EXTRA = {
    "NO_INTERNET": [
        "los nya merah kak dari subuh",
        "lampu los merah terus padahal modem udah dimatiin nyalain",
        "di modem ada lampu merah tulisannya los",
        "indikator los merah, wifi ga ada internetnya",
        "min los merah nih, minta tolong dicek jaringannya",
        "lampu los kelap kelip merah abis hujan angin semalem",
        "modem huawei saya los merah kedip",
        "modem fiberhome lampu los nyala, lampu pon mati",
        "ont zte los nya merah ga ilang ilang",
        "lampu pon padam, los merah",
        "pon kedip terus los merah, internet gabisa",
        "los merah udah 2 hari belum ada teknisi",
        "habis mati listrik lampu los jadi merah",
        "sinyal optik hilang kata modemnya",
        "tidak ada sinyal fiber ke modem, los menyala",
        "kabel fiber luar rumah putus ketarik mobil box",
        "kabel indihome di jalan putus kesenggol truk sampah",
        "kabel dropcore putus kena layangan",
        "kabel optik dari tiang ke rumah jatuh ke jalan",
        "kabel hitam indihome yang dari tiang putus",
        "kabel fo di plafon rusak dimakan tikus, wifi mati semua",
        "kabel fiber kepotong tukang waktu renovasi",
        "tetangga nebang pohon kena kabel indihome sampai putus",
        "galian di depan rumah bikin kabel fiber putus",
        "kabel indihome kebakar di tiang, internet serumah mati",
        "sambungan fiber di odp kayaknya lepas, los merah",
        "satu gang los merah semua kak",
        "lampu internet di modem mati, yang nyala cuma los merah",
        "modem nyala normal tapi losnya merah",
        "power hijau, los merah, ga bisa internetan",
    ],
    "OUT_OF_SCOPE": [
        "internet saya diisolir, cara bukanya gimana",
        "kena isolir padahal cuma telat sehari",
        "layanan saya di isolir karena belum bayar",
        "muncul halaman isolir pas buka browser",
        "tiap buka web diarahkan ke halaman tagihan telkom",
        "wifi keblokir gara gara nunggak bulan lalu",
        "internet diputus karena telat bayar, udah saya lunasi",
        "kapan isolir dibuka setelah pembayaran",
        "sudah bayar tunggakan tapi masih status isolir",
        "tolong buka isolir nomor saya",
        "buka blokir internet setelah bayar berapa lama",
        "internet dimatikan karena tagihan belum lunas",
        "nunggak 2 bulan, apa langsung diputus internetnya",
        "layanan dinonaktifkan sementara karena tagihan",
        "ada tulisan segera lakukan pembayaran waktu mau browsing",
        "akun indihome saya terblokir belum bayar",
        "pembayaran telat, internet ga bisa dipakai sampai lunas ya",
        "notif isolir muncul terus padahal udah transfer",
        "denda keterlambatan buka isolir berapa",
        "internet saya ditutup sementara karena jatuh tempo",
        "minta dispensasi biar ga diisolir dulu",
        "lupa bayar indihome, sekarang koneksinya diblokir",
        "bisa nyicil tunggakan supaya internet aktif lagi",
        "cek status isolir pelanggan",
        "nomor kontak saya udah berubah, updatenya lewat mana",
        "ubah alamat email akun myindihome",
        "cuaca jakarta hari ini gimana",
        "tolong bikinin puisi dong",
        "plasa telkom buka jam berapa",
        "mau lapor sales yang nipu",
    ],
    "GANGGUAN_PERANGKAT": [
        "semua lampu modem mati, ga ada yang nyala",
        "modem ga mau hidup walau udah ganti colokan",
        "adaptor modem panas terus bau gosong",
        "modem jatuh, casingnya pecah",
        "modem kesiram air ga bisa nyala",
        "modem hang harus dicabut dulu baru normal",
        "modem suka restart sendiri",
        "tombol power modem copot",
        "port lan 2 di modem ga jalan",
        "colokan lan di modem longgar",
        "kabel lan ke komputer rusak, minta ganti",
        "kabel power modem putus",
        "lampu wlan di modem ga nyala",
        "nama wifi indihome saya ilang dari daftar",
        "lupa password wifi, cara gantinya gimana",
        "stb stuck di logo indihome",
        "stb ga bisa nyala lampunya merah",
        "remote stb ga respon padahal baterai baru",
        "modem udah tua minta ditukar baru",
        "antena modem patah",
    ],
    "KONEKSI_TIDAK_STABIL": [
        "sebentar konek sebentar enggak",
        "zoom sering kelempar pas meeting",
        "tiap 10 menit wifinya lepas sendiri",
        "internet on off on off dari kemarin",
        "koneksi suka ngedrop kalau malam terus balik lagi",
        "game sering reconnecting",
        "kalau hujan internetnya ilang timbul",
        "video call putus terus tiap 5 menit",
        "sinyal wifi hilang muncul terus",
        "kadang bisa kadang engga internetnya",
        "vpn kantor sering disconnect di wifi rumah",
        "koneksi putus sebentar terus nyambung lagi berkali kali",
        "wifi sering lepas dari hp padahal deket modem",
        "tiap sore koneksinya nyambung putus",
        "live streaming saya keputus mulu",
    ],
    "INTERNET_LAMBAT": [
        "wifi 5 ghz saya kok pelan banget",
        "yang 2.4 ghz lemot, yang 5 ghz lumayan",
        "buka google aja lama banget loadingnya",
        "zoom gambarnya pecah pecah karena internet pelan",
        "netflix muter muter terus",
        "langganan 50 mbps cuma dapet 3 mbps",
        "kirim lampiran email aja nunggunya lama",
        "ping ml merah terus",
        "tiktok ga muter muter, lemot parah",
        "kalau malam lemotnya minta ampun",
        "download game 1 gb seharian ga kelar",
        "internet jalan tapi pelan kayak siput",
        "youtube cuma kuat 240p",
        "hasil speedtest jauh di bawah paket",
        "lemot banget padahal cuma 2 hp yang konek",
    ],
}


def main() -> None:
    out = Path(__file__).with_name("train_extra.csv")
    rows = [(text, intent, "extra_llm_v1") for intent, texts in EXTRA.items() for text in texts]
    with out.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["text", "intent", "source"])
        w.writerows(rows)
    print(f"{len(rows)} utterances -> {out}")


if __name__ == "__main__":
    main()
