#!/usr/bin/env python3
"""Generate 6 realistic multi-page Uzbek PDF manuals in sample_docs/.

Uses PyMuPDF (fitz.Story) with Unicode font support (Uzbek Latin & Cyrillic).
Run inside Docker (`docker compose exec web python scripts/generate_sample_pdfs.py`)
or locally with PyMuPDF installed.
"""
from __future__ import annotations

from pathlib import Path

import fitz

OUTPUT_DIR = Path(__file__).resolve().parent.parent / "sample_docs"

# Realistic multi-page Uzbek documents (6 files, 5-8 pages each, 38 pages total).
# Content intentionally uses varied natural Uzbek phrasing so semantic queries
# can be evaluated on genuine meaning rather than naive keyword matching.
DOCUMENTS: list[dict] = [
    {
        "filename": "mehnat_munosabatlari_qollanmasi.pdf",
        "header": "Mehnat munosabatlari bo'yicha amaliy qo'llanma",
        "pages": [
            (
                "1-bob. Umumiy qoidalar va mehnat shartnomasi asoslari",
                [
                    "Mehnat munosabatlari xodim va ish beruvchi o'rtasidagi o'zaro huquq va majburiyatlarga asoslanadi. Har bir xodim o'z mutaxassisligi va malakasiga muvofiq ish bilan ta'minlanish, xavfsiz mehnat sharoitlariga ega bo'lish hamda belgilangan vaqtda oylik mukofot olish huquqiga ega.",
                    "Mehnat shartnomasi yozma shaklda ikki nusxada tuziladi va tomonlar imzolagan kundan boshlab kuchga kiradi. Shartnomada ish joyi, lavozim majburiyatlari, ishga kirish sanasi, mehnatga haq to'lash shartlari hamda ish vaqti rejimi aniq ko'rsatilishi shart.",
                    "Shartnoma nomuayyan muddatga yoki qonunchilikda nazarda tutilgan hollarda uch yilgacha bo'lgan muddatli asosda tuzilishi mumkin. Xodimni amalda ishga qo'yish, hatto hujjat rasmiylashtirilmagan bo'lsa ham, mehnat munosabatlari boshlanganligini anglatadi.",
                ],
            ),
            (
                "2-bob. Maoshni hisoblash tartibi va rag'batlantirish tizimi",
                [
                    "Xodimlarga oylik to'lovlarni aniqlash tashkilotda tasdiqlangan shtat jadvali, tarif stavkasi va amalda bajarilgan ish hajmiga qarab amalga oshiriladi. Asosiy lavozim okladidan tashqari malaka toifasi, uzoq yillik tajriba hamda tungi smenadagi faoliyat uchun qo'shimcha ustamalar belgilanadi.",
                    "Vaqtboy tizimda oylik daromad xodimning haqiqatda ishlagan kunlari yoki soatlari sonini kunlik tarif stavkasiga ko'paytirish yo'li bilan chiqariladi. Ishbay tizimda esa ishlab chiqarilgan mahsulot birligi yoki ko'rsatilgan xizmat hajmi uchun belgilangan narxlar asos qilib olinadi.",
                    "Oylik mukofot puli har oyda kamida ikki marta — oy o'rtasida avans va keyingi oyning beshinchi sanasidan kechiktirmay yakuniy hisob-kitob shaklida bank kartasiga o'tkaziladi. Dam olish yoki bayram kunlarida jalb etilgan faoliyat uchun kamida ikki baravar miqdorda qo'shimcha to'lov amalga oshiriladi.",
                    "Xodimning roziligisiz oylik to'lovdan ushlab qolishga faqat qonunda ko'rsatilgan soliqlar, sud ijro hujjatlari va ortiqcha to'langan hisob-kitob xatolari bo'yicha yo'l qo'yiladi, biroq jami chegirmalar umumiy summaning ellik foizidan oshmasligi lozim.",
                ],
            ),
            (
                "3-bob. Yillik asosiy va qo'shimcha mehnat ta'tili",
                [
                    "Har bir xodimga ish yili davomida ish joyi va o'rtacha oylik daromadi saqlangan holda yillik asosiy ta'til beriladi. Qonunchilikka muvofiq, asosiy haq to'lanadigan ta'tilning eng kam davomiyligi yigirma bir kalendar kunidan iboratdir.",
                    "Birinchi ish yili uchun ta'tildan foydalanish huquqi xodim tashkilotda uzluksiz olti oy faoliyat yuritganidan so'ng yuzaga keladi. Homilador ayollar, voyaga yetmagan xodimlar hamda nogironligi bo'lgan shaxslar uchun olti oylik muddat o'tmasdan ham ta'til rasmiylashtirilishi mumkin.",
                    "Zararli mehnat sharoitida ishlaydiganlar, noqulay iqlim hududlarida faoliyat yurituvchilar va ko'p yillik stajga ega mutaxassislar uchun asosiy muddatdan tashqari qo'shimcha ta'til kunlari qo'shib beriladi. Ish beruvchi bilan kelishuvga ko'ra ta'tilni qismlarga bo'lish mumkin, bunda bir qism kamida o'n to'rt kalendar kunidan kam bo'lmasligi kerak.",
                ],
            ),
            (
                "4-bob. Sinov muddati va ishga moslashish davri",
                [
                    "Ishga qabul qilishda xodimning topshirilayotgan vazifaga layoqatini tekshirish maqsadida dastlabki sinov muddati belgilanishi mumkin. Oddiy lavozimlar uchun bu davr uch oydan, rahbar xodimlar va bosh buxgalterlar uchun esa olti oydan oshmasligi kerak.",
                    "Homilador ayollar, uch yoshga to'lmagan bolasi bor onalar, kollej yoki oliy ta'lim muassasasini yangi bitirib birinchi marta ishga kirayotgan yosh mutaxassislar uchun sinov muddati qo'llanilmaydi.",
                    "Agar sinov davri yakunlangach xodim o'z vazifasini bajarishda davom etsa va tomonlardan hech biri e'tiroz bildirmasa, u sinovdan muvaffaqiyatli o'tgan hisoblanadi. Sinov natijasi qoniqarsiz bo'lsa, ish beruvchi uch kun avval yozma ogohlantirib shartnomani bekor qilish huquqiga ega.",
                ],
            ),
            (
                "5-bob. Xizmat safari va kompensatsiya xarajatlari",
                [
                    "Xodim rahbariyatning yozma buyrug'iga asosan doimiy ish joyidan tashqaridagi boshqa hududga ma'lum topshiriqni bajarish uchun yuborilishi xizmat safari deb ataladi. Safar davrida xodimning ish o'rni va o'rtacha oylik maoshi to'liq saqlanib qoladi.",
                    "Tashkilot safarga ketayotgan xodimning yo'l chiptalari, mehmonxonada yashash to'lovlari hamda kunlik ovqatlanish xarajatlarini oldindan avans tarzida qoplab beradi. Safardan qaytgandan so'ng uch ish kuni ichida tasdiqlovchi kvitansiya va chiptalar bilan buxgalteriyaga hisobot topshiriladi.",
                ],
            ),
            (
                "6-bob. Masofaviy ish rejimi va moslashuvchan grafik",
                [
                    "Zamonaviy tashkilotlarda axborot-kommunikatsiya texnologiyalari yordamida ofisdan tashqarida faoliyat yuritish, ya'ni masofaviy ishlash tartibi keng qo'llanilmoqda. Bunday rejimda xodim va rahbariyat o'rtasida elektron aloqa kanallari, hisobot topshirish vaqti va natijalarni qabul qilish mezonlari kelishib olinadi.",
                    "Masofaviy ishlayotgan xodimlarning mehnat huquqlari, yillik dam olish muddatlari va ijtimoiy kafolatlari ofisda ishlovchi hamkasblari bilan to'liq tengdir. Zarur hollarda ish beruvchi xodimni korporativ noutbuk va internet aloqasi xarajatlari kompensatsiyasi bilan ta'minlaydi.",
                ],
            ),
            (
                "7-bob. Mehnat intizomi va intizomiy choralar",
                [
                    "Ichki mehnat tartib-qoidalariga rioya qilish har bir xodimning asosiy burchidir. Ishga sababsiz kechikish, topshiriqlarni qo'pol ravishda buzish yoki korporativ mulkka zarar yetkazish intizomiy qilmish sifatida baholanadi.",
                    "Qonunchilikda uch turdagi intizomiy jazo nazarda tutilgan: hayfsan e'lon qilish, o'rtacha oylik daromadning o'ttiz foizigacha jarima solish hamda jiddiy yoki takroriy qoidabuzarlikda mehnat shartnomasini bekor qilish. Jazo qo'llashdan oldin xodimdan yozma tushuntirish xati olinishi shart.",
                ],
            ),
            (
                "8-bob. Mehnat muhofazasi va ish joyida xavfsizlik",
                [
                    "Ish beruvchi barcha xodimlar uchun sanitariya-gigiyena normalariga mos, yorug' va xavfsiz mehnat muhitini yaratishga majbur. Yangi kelgan har bir mutaxassis ishga kirishishdan oldin yong'in xavfsizligi va elektr jihozlaridan foydalanish bo'yicha yo'riqnomadan o'tkaziladi.",
                    "Ishlab chiqarishda baxtsiz hodisa yuz berganda zudlik bilan birinchi tibbiy yordam ko'rsatilishi, maxsus komissiya tuzilib sabablari o'rganilishi va jabrlangan xodimning davolanish hamda vaqtincha mehnatga layoqatsizlik nafaqasi to'liq to'lab berilishi zarur.",
                ],
            ),
        ],
    },
    {
        "filename": "soliq_va_buxgalteriya_asoslari.pdf",
        "header": "Soliq tizimi va buxgalteriya hisobi bo'yicha qo'llanma",
        "pages": [
            (
                "1-bob. O'zbekiston soliq tizimining asosiy tamoyillari",
                [
                    "Soliq tizimi davlat byudjetini shakllantirish va iqtisodiy barqarorlikni ta'minlashning asosiy vositasidir. Soliq solish majburiylik, adolatlilik, oshkoralik hamda soliq to'lovchining haqligi prezumpsiyasi tamoyillariga tayanadi.",
                    "Agar soliq qonunchiligi hujjatlarida bartaraf etib bo'lmaydigan qarama-qarshiliklar yoki noaniqliklar mavjud bo'lsa, ular barcha hollarda soliq to'lovchining foydasiga talqin qilinadi. Yuridik va jismoniy shaxslar o'z daromadlari hamda mol-mulki bo'yicha hisobdorlik yuritadi.",
                ],
            ),
            (
                "2-bob. Jismoniy shaxslar daromad solig'i va soliq yengilliklari",
                [
                    "O'zbekiston Respublikasi rezidenti bo'lgan jismoniy shaxslarning mehnat faoliyatidan olgan daromadlariga o'n ikki foiz miqdorida yagona stavkada daromad solig'i (JShDS) solinadi. Soliq summasi ish beruvchi — soliq agenti tomonidan har oyda ushlab qolinib byudjetga o'tkaziladi.",
                    "Qonunchilikda bir qator ijtimoiy va rag'batlantiruvchi soliq yengilliklari belgilangan. Xususan, fuqarolarning o'zi yoki farzandlarining oliy o'quv yurtlarida kontrakt asosida ta'lim olishi uchun yo'naltirgan ish haqi qismi daromad solig'idan ozod etiladi.",
                    "Shuningdek, yosh oilalarning ipoteka krediti va uning foizlarini so'ndirishga qaratilgan mablag'lari, nogironligi bo'lgan shaxslarning belgilangan me'yordagi daromadlari hamda davlat pensiyalari va stipendiyalar soliqqa tortilmaydigan toifaga kiradi.",
                ],
            ),
            (
                "3-bob. Qo'shilgan qiymat solig'i (QQS) va hisobvaraq-fakturalar",
                [
                    "Yillik tovar aylanmasi bir milliard so'mdan oshgan korxonalar hamda import faoliyati bilan shug'ullanuvchi tadbirkorlar qo'shilgan qiymat solig'i to'lovchilari hisoblanadi. QQSning standart stavkasi o'n ikki foiz etib belgilangan.",
                    "Tovar va xizmatlarni realizatsiya qilishda barcha operatsiyalar maxsus elektron hisobvaraq-faktura (EHF) tizimi orqali rasmiylashtiriladi. Xarid qilingan xomashyo va xizmatlar bo'yicha to'langan kiruvchi QQS summasi sotishdan hisoblangan soliqdan chegirib tashlanadi (hisobga olish mexanizmi).",
                ],
            ),
            (
                "4-bob. Kichik biznes uchun aylanmadan olinadigan soliq",
                [
                    "Yillik jami daromadi bir milliard so'mgacha bo'lgan kichik tadbirkorlik subyektlari QQS va foyda solig'i o'rniga soddalashtirilgan tartibda aylanmadan olinadigan soliqni tanlashlari mumkin. Bazaviy stavka umumiy tushumning to'rt foizini tashkil etadi.",
                    "Bundan tashqari, tadbirkorlar qat'iy belgilangan summada soliq to'lash rejimiga ham o'tish huquqiga ega. Bu rejim kichik korxonalar uchun buxgalteriya hisobini keskin yengillashtiradi va moliyaviy rejalashtirishni osonlashtiradi.",
                ],
            ),
            (
                "5-bob. Hisobot topshirish muddatlari, kechikish va penya",
                [
                    "Soliq hisobotlari faqat elektron shaklda soliq to'lovchining shaxsiy kabineti (my3.soliq.uz) orqali topshiriladi. Oylik hisobotlar keyingi oyning o'n beshinchi yoki yigirmanchi sanasigacha, yillik moliyaviy hisobotlar esa keyingi yilning birinchi martigacha taqdim etiladi.",
                    "Belgilangan muddatda to'lanmagan soliq qarzdorligi uchun har bir kechiktirilgan kun uchun Markaziy bank asosiy stavkasining uch yuzdan bir qismi miqdorida penya hisoblanadi. Hisobotni o'z vaqtida topshirmaslik ma'muriy jarimaga sabab bo'lishi mumkin.",
                ],
            ),
            (
                "6-bob. Buxgalteriya balansi va asosiy vositalar amortizatsiyasi",
                [
                    "Korxonaning moliyaviy holati buxgalteriya balansida aktivlar, majburiyatlar va xususiy kapital kesimida aks ettiriladi. Asosiy balans tenglamasiga ko'ra aktivlar doimo majburiyatlar va kapital yig'indisiga teng bo'lishi kerak.",
                    "Bino, uskuna, transport va kompyuter texnikasi kabi asosiy vositalarning qiymati ularning xizmat muddati davomida eskirish (amortizatsiya) ajratmalari orqali mahsulot tannarxiga asta-sekin o'tkazib boriladi. Kompyuter texnikasi uchun yillik amortizatsiya me'yori odatda qirq foizgacha belgilanadi.",
                ],
            ),
            (
                "7-bob. Soliq tekshiruvlari: kameral va sayyor audit",
                [
                    "Soliq organlari tadbirkorlar faoliyatini xavfni tahlil qilish tizimi asosida nazorat qiladi. Kameral tekshiruv soliq idorasi binosida, taqdim etilgan elektron hisobotlar va hisobvaraq-fakturalarni avtomatik solishtirish orqali o'tkaziladi.",
                    "Agar hisobotlarda tafovut aniqlansa, korxonaga tushuntirish berish yoki aniqlashtirilgan hisobot topshirish uchun talabnoma yuboriladi. Sayyor tekshiruv esa kassa apparatlaridan foydalanish, chek berish va ombordagi qoldiqlarni joyida tekshirishga qaratilgan bo'ladi.",
                ],
            ),
        ],
    },
    {
        "filename": "axborot_xavfsizligi_nizomi.pdf",
        "header": "Korporativ axborot xavfsizligi nizomi",
        "pages": [
            (
                "1-bob. Axborot xavfsizligi siyosatining maqsadi",
                [
                    "Ushbu nizom tashkilotning raqamli aktivlari, mijozlar bazasi, tijorat sirlari hamda ichki axborot tizimlarini ruxsatsiz kirish, o'zgartirish va yo'qotishdan himoya qilish bo'yicha majburiy standartlarni belgilaydi.",
                    "Axborot xavfsizligi uchta fundamental tamoyilga asoslanadi: maxfiylik (ma'lumotga faqat vakolatli shaxslar kirishi), yaxlitlik (ma'lumotlarning ruxsatsiz buzilmasligi) va mavjudlik (tizimlarning uzluksiz ishlashi).",
                ],
            ),
            (
                "2-bob. Kirish kalitlari va ikki bosqichli autentifikatsiya talablari",
                [
                    "Barcha korporativ hisob qaydnomalari uchun kuchli maxfiy kirish kombinatsiyasi o'rnatilishi shart. Maxfiy kalit kamida o'n ikki ta belgidan iborat bo'lishi, unda katta va kichik harflar, raqamlar hamda maxsus belgilar qatnashishi talab etiladi.",
                    "Tug'ilgan sana, ism-sharif, ketma-ket raqamlar yoki lug'atdagi oddiy so'zlardan foydalanish qat'iyan man etiladi. Bitta kirish kalitini bir nechta turli xizmatlarda takroran ishlatish mumkin emas; buning o'rniga tasdiqlangan menejer dasturlaridan foydalanish tavsiya qilinadi.",
                    "Elektron pochta, VPN, bulutli omborlar va ma'lumotlar bazasi panellariga kirishda albatta ikki bosqichli tasdiqlash (2FA / MFA — mobil autentifikator ilovasi yoki apparat kaliti) yoqilgan bo'lishi zarur. Kirish ma'lumotlarini qog'ozga yozib monitorga yopishtirib qo'yish yoki messenjerda yuborish xavfsizlik qoidalarining qo'pol buzilishidir.",
                ],
            ),
            (
                "3-bob. Fishing hujumlari va ijtimoiy muhandislikdan himoya",
                [
                    "Zamonaviy kiberhujumlarning aksariyati texnik zaifliklardan emas, balki xodimlarning e'tiborsizligidan foydalanuvchi soxta xatlar (fishing) orqali amalga oshiriladi. Tajovuzkorlar ko'pincha rahbariyat, bank yoki IT bo'limi nomidan shoshilinch harakat talab qiluvchi xabarlar yuboradi.",
                    "Noma'lum jo'natuvchidan kelgan havolalarni bosmaslik, biriktirilgan arxiv va makroslarni ochmaslik hamda domen manzilini sinchiklab tekshirish lozim. Shubhali xabar aniqlanganda darhol axborot xavfsizligi xizmatiga xabar beriladi.",
                ],
            ),
            (
                "4-bob. Zaxira nusxalash (Backup) va tiklash strategiyasi",
                [
                    "Muhim ma'lumotlar bazalari, moliyaviy hujjatlar va tizim konfiguratsiyalari muntazam ravishda zaxira nusxaga olinadi. Tashkilotda 3-2-1 zaxiralash qoidasi qo'llaniladi: ma'lumotning kamida uchta nusxasi, ikki xil saqlash muhitida va bitta nusxasi tashqi geografik hududda (off-site) shifrlangan holda saqlanadi.",
                    "Zaxira nusxalarning yaroqliligi har chorakda bir marta sinov muhitida tiklash mashg'uloti (restore drill) o'tkazish orqali tekshiriladi. Bu ransomware (tovlamachi virus) hujumi sodir bo'lganda ham tizimni qisqa fursatda tiklash imkonini beradi.",
                ],
            ),
            (
                "5-bob. Ma'lumotlarni shifrlash va tarmoq himoyasi",
                [
                    "Maxfiy toifadagi barcha fayllar saqlash jarayonida AES-256 standarti bo'yicha, tarmoq orqali uzatishda esa kamida TLS 1.3 protokoli yordamida shifrlanishi lozim. Xodimlarning ishchi noutbuklarida qattiq diskni to'liq shifrlash (BitLocker yoki FileVault) yoqilgan bo'lishi majburiy.",
                    "Jamoat joylaridagi ochiq Wi-Fi tarmoqlaridan korporativ resurslarga faqat rasmiy shifrlangan VPN tunneli orqali ulanishga ruxsat beriladi. Ruxsatsiz USB flesh-disklarni korporativ kompyuterlarga ulash cheklanadi.",
                ],
            ),
            (
                "6-bob. Kiberhodisalarga tezkor javob berish tartibi",
                [
                    "Kompyuterda g'ayritabiiy sekinlashish, fayllarning kutilmaganda shifrlanib qolishi yoki ruxsatsiz kirish haqida ogohlantirish paydo bo'lsa, xodim qurilmani darhol tarmoqdan uzishi va o'n besh daqiqa ichida IT xavfsizlik guruhiga xabar berishi kerak.",
                    "Hodisa bartaraf etilgandan so'ng besh ish kuni ichida sabab-oqibat tahlili (post-mortem hisoboti) tayyorlanib, kelgusida shunday holatlarning oldini olish bo'yicha texnik va tashkiliy choralar joriy etiladi.",
                ],
            ),
        ],
    },
    {
        "filename": "shartnoma_huquqi_qollanma.pdf",
        "header": "Shartnoma huquqi va tijorat bitimlari qo'llanmasi",
        "pages": [
            (
                "1-bob. Bitim tushunchasi, oferta va aksept",
                [
                    "Fuqarolik-huquqiy shartnoma ikki yoki undan ortiq shaxsning huquq va majburiyatlarni belgilash, o'zgartirish yoki tugatishga qaratilgan o'zaro kelishuvidir. Tomonlar qonun doirasida shartnoma shartlarini erkin belgilash huquqiga ega.",
                    "Bir tomonning aniq shartlar bilan bitim tuzish haqidagi rasmiy taklifi oferta, ikkinchi tomonning ushbu taklifni to'liq va so'zsiz qabul qilishi esa aksept deb yuritiladi. Aksept qabul qilingan paytdan e'tiboran bitim tuzilgan hisoblanadi.",
                ],
            ),
            (
                "2-bob. Shartnomaning muhim shartlari va narx belgilash",
                [
                    "Har qanday tijorat bitimida predmet (aniq tovar nomi, miqdori yoki xizmat mazmuni), bajarish muddati, umumiy qiymat va hisob-kitob tartibi aniq ko'rsatilishi kerak. Muhim shartlar bo'yicha kelishuvga erishilmasa, shartnoma tuzilmagan deb topilishi mumkin.",
                    "To'lovlar oldindan bo'nak (avans), bosqichma-bosqich yoki xizmat topshirish-qabul qilish dalolatnomasi imzolanganidan so'ng kelishilgan bank kunlari ichida amalga oshiriladi.",
                ],
            ),
            (
                "3-bob. Kelishuvni muddatidan oldin tugatish va bir tomonlama rad etish",
                [
                    "Tuzilgan kelishuvni muddatidan oldin yakunlash tomonlarning o'zaro yozma roziligi asosida qo'shimcha bitim imzolash yo'li bilan amalga oshiriladi. Bunda tomonlar tugatish sanasigacha bajarilgan majburiyatlar bo'yicha o'zaro yakuniy solishtirma dalolatnoma tuzadilar.",
                    "Bir tomonlama rad etishga faqat ikkinchi taraf majburiyatlarini jiddiy ravishda buzganda (masalan, yetkazib berishni o'ttiz kundan ortiq kechiktirganda yoki sifatsiz mahsulot topshirganda) yo'l qo'yiladi. Tashabbuskor taraf kamida o'n besh kun avval sabablarini ko'rsatgan holda yozma bildirishnoma yuborishi lozim.",
                    "Agar ikkinchi tomon belgilangan muddatda e'tiroz bildirmasa yoki kamchiliklarni bartaraf etmasa, bitim tugatilgan hisoblanadi. Kelishuvga erishilmagan bahsli hollarda tugatish masalasi vakolatli iqtisodiy sud qarori bilan hal qilinadi.",
                ],
            ),
            (
                "4-bob. Majburiyatlarni buzganlik uchun jarima va penya",
                [
                    "Tovar yetkazib berish yoki to'lovni amalga oshirish muddatlari buzilganda aybdor taraf neustoyka (penya yoki jarima) to'laydi. Odatda har bir kechiktirilgan kun uchun majburiyatning bajarilmagan qismining 0,4 foizi miqdorida penya qo'llaniladi, lekin umumiy summa kechiktirilgan qismning ellik foizidan oshmaydi.",
                    "Neustoyka to'lanishi qarzdorni asosiy majburiyatni bajarishdan hamda yetkazilgan haqiqiy zararni qoplashdan ozod etmaydi.",
                ],
            ),
            (
                "5-bob. Fors-major (yengib bo'lmas kuch) holatlari",
                [
                    "Tabiiy ofatlar (zilzila, suv toshqini, yong'in), harbiy harakatlar yoki davlat organlarining taqiqlovchi qarorlari tufayli majburiyatni bajarish imkonsiz bo'lib qolsa, tomonlar kechikish uchun javobgarlikdan ozod qilinadi.",
                    "Fors-major holatiga duch kelgan taraf besh kun ichida ikkinchi tomonni yozma ravishda xabardor qilishi va Savdo-sanoat palatasi yoki vakolatli organ tomonidan berilgan rasmiy tasdiqnoma hujjatini taqdim etishi shart.",
                ],
            ),
            (
                "6-bob. Nizolarni sudgacha hal qilish va iqtisodiy sud tartibi",
                [
                    "Shartnoma ijrosi jarayonida kelib chiqqan kelishmovchiliklar avvalo muzokaralar va rasmiy yozma talabnoma (pretenziya) yuborish orqali hal etiladi. Talabnomani olgan taraf unga o'n besh kalendar kuni ichida asoslantirilgan javob qaytarishi kerak.",
                    "Sudgacha tartibda kelishuvga erishilmasa, da'vogar davlat bojini to'lab, javobgar joylashgan hududdagi iqtisodiy sudga da'vo arizasi bilan murojaat qiladi.",
                ],
            ),
        ],
    },
    {
        "filename": "korporativ_boshqaruv_va_kadrlar.pdf",
        "header": "Korporativ boshqaruv va kadrlar siyosati qo'llanmasi",
        "pages": [
            (
                "1-bob. Yangi xodimlarni moslashtirish (Onboarding) dasturi",
                [
                    "Yangi mutaxassisning jamoaga tez va samarali qo'shilib ketishi uchun to'qson kunlik tizimli moslashtirish dasturi qo'llaniladi. Birinchi ish kunida xodimga murabbiy (mentor) biriktiriladi, zarur texnika va ichki tizimlarga kirish huquqlari taqdim etiladi.",
                    "Birinchi oy yakunida dastlabki qayta aloqa suhbati o'tkazilib, xodimning vazifalarni tushunish darajasi va qo'shimcha yordam ehtiyojlari aniqlanadi. Uch oy oxirida esa erishilgan natijalar baholanib, keyingi yarim yillik maqsadlar belgilanadi.",
                ],
            ),
            (
                "2-bob. Samaradorlikni baholash: KPI va OKR metodologiyasi",
                [
                    "Xodimlar va bo'limlar faoliyati natijadorligini xolis o'lchash uchun KPI (asosiy samaradorlik ko'rsatkichlari) hamda OKR (maqsadlar va asosiy natijalar) tizimlari birgalikda qo'llaniladi. KPI kundalik barqaror operatsion ko'rsatkichlarni, OKR esa strategik o'sish marralarini belgilaydi.",
                    "Har chorak yakunida rahbar va xodim birgalikda ko'rsatkichlar bajarilishini tahlil qiladi. Rejani yuz foizdan yuqori bajargan jamoalar choraklik bonus jamg'armasidan rag'batlantiriladi.",
                ],
            ),
            (
                "3-bob. Malaka oshirish va kasbiy rivojlantirish",
                [
                    "Tashkilot xodimlarning doimiy o'rganishini strategik ustuvorlik deb biladi. Har bir xodim uchun yillik shaxsiy rivojlanish rejasi tuzilib, mutaxassisligi bo'yicha kurslar, xalqaro sertifikatlar va konferensiyalar xarajatlarining yetmish foizidan yuz foizigacha kompaniya hisobidan moliyalashtiriladi.",
                    "Ichki bilim almashish madaniyatini rivojlantirish maqsadida har oyda tajribali mutaxassislar ishtirokida ochiq mahorat darslari va texnik seminarlar tashkil etiladi.",
                ],
            ),
            (
                "4-bob. Ichki kommunikatsiya va yig'ilish madaniyati",
                [
                    "Samarali muloqot uchun har bir ishchi uchrashuv oldindan aniq kun tartibi (agenda) bilan rejalashtiriladi va qirq besh daqiqadan oshmasligi tavsiya etiladi. Yig'ilish yakunida qabul qilingan qarorlar, mas'ul shaxslar va aniq muddatlar bayonnomada qayd etiladi.",
                    "Muhim loyihaviy qarorlar faqat og'zaki kelishuvda qolib ketmasligi, balki korporativ vazifalar tizimida yoki rasmiy elektron pochtada hujjatlashtirilishi shart.",
                ],
            ),
            (
                "5-bob. Manfaatlar to'qnashuvi va korporativ etika kodeksi",
                [
                    "Xodimlar xizmat vazifalarini bajarishda shaxsiy moliyaviy yoki qarindoshlik manfaatlarini tashkilot manfaatlaridan ustun qo'ymasliklari shart. Xaridlar va tender jarayonlarida ishtirok etuvchi shaxslar manfaatlar to'qnashuvi yo'qligi to'g'risida deklaratsiya to'ldiradilar.",
                    "Tashkilotda har qanday kamsitish, korrupsiya ko'rinishlari yoki nomaqbul muomalaga mutlaqo toqatsizlik tamoyili amal qiladi. Xodimlar qoidabuzarliklar haqida maxfiy ishonch kanali orqali xabar berish huquqiga ega.",
                ],
            ),
            (
                "6-bob. Loyihalarni boshqarish va risklarni kamaytirish",
                [
                    "Har bir yirik tashabbus boshlanishidan oldin loyiha pasporti, byudjet smetasi, bosqichma-bosqich kalendar reja hamda ehtimoliy xatarlar (risklar) reyestri ishlab chiqiladi.",
                    "Yuqori ta'sirga ega xatarlar uchun oldindan zaxira rejasi tayyorlanadi. Haftalik qisqa holat hisobotlari (status update) orqali kechikishlar va resurs tanqisligi erta bosqichda aniqlanib bartaraf etiladi.",
                ],
            ),
        ],
    },
    {
        "filename": "raqamli_xizmatlar_va_elektron_hujjat.pdf",
        "header": "Raqamli xizmatlar va elektron hujjat aylanishi qo'llanmasi",
        "pages": [
            (
                "1-bob. Elektron raqamli imzo (ERI) va yuridik kuch",
                [
                    "Elektron raqamli imzo kriptografik usullar yordamida yaratilgan noyob elektron kalit bo'lib, raqamli hujjatning haqiqiyligini va uni imzolagan shaxsning shaxsini tasdiqlaydi. Qonunchilikka ko'ra ERI qo'lda qo'yilgan imzo va muhr bilan teng yuridik kuchga ega.",
                    "ERI kalitini Davlat xizmatlari markazlaridan yoki e-imzo.uz portali orqali masofadan turib olish mumkin. Kalit egasi o'z yopiq kaliti va uning parolini uchinchi shaxslarga bermaslik uchun shaxsan javobgardir.",
                ],
            ),
            (
                "2-bob. Yagona interaktiv davlat xizmatlari portali (my.gov.uz)",
                [
                    "Yagona portal fuqarolar va tadbirkorlarga yuzlab davlat xizmatlaridan navbatsiz, kunning istalgan vaqtida onlayn foydalanish imkonini beradi. Xususan, ma'lumotnomalar olish, biznesni ro'yxatdan o'tkazish, ko'chmas mulk kadastrini rasmiylashtirish va kommunal qarzdorlikni tekshirish elektron shaklda amalga oshiriladi.",
                    "Portal orqali murojaat qilinganda davlat boji va yig'imlar summasidan o'n foiz chegirma taqdim etiladi. Barcha tayyor hujjatlar QR-kod bilan himoyalangan bo'lib, haqiqiyligini istalgan tashkilot soniyalar ichida tekshira oladi.",
                ],
            ),
            (
                "3-bob. Elektron hujjat aylanishi va raqamli arxivlash",
                [
                    "Tashkilot ichida buyruqlar, xizmat yozishmalari, bayonnomalar va shartnomalarni qog'ozsiz shaklda yuritish vaqtni tejaydi va hujjatlar yo'qolishining oldini oladi. Har bir hujjat tizimda noyob ro'yxat raqami, yaratilgan sana va imzolash tarixi (audit log) bilan saqlanadi.",
                    "Elektron arxivda uzoq muddatli hujjatlar PDF/A standartida saqlanishi tavsiya etiladi, chunki bu format o'nlab yillar o'tgach ham matn va shriftlarning o'zgarishsiz ochilishini kafolatlaydi.",
                ],
            ),
            (
                "4-bob. Bulutli xizmatlar va ochiq ma'lumotlar portali",
                [
                    "Davlat va tijorat tashkilotlari axborot tizimlarini ishonchli data-markazlardagi bulutli infratuzilmada joylashtirish orqali apparat xarajatlarini optimallashtiradi va yuqori yuklamalarga moslashuvchanlikni oshiradi.",
                    "Ochiq ma'lumotlar portali orqali statistik ko'rsatkichlar, byudjet ijrosi va transport jadvallari mashina o'qiydigan JSON va CSV formatlarida e'lon qilinib, dasturchilar hamda tahlilchilar uchun yangi raqamli mahsulotlar yaratishga zamin yaratadi.",
                ],
            ),
            (
                "5-боб. Электрон мурожаатларни кўриб чиқиш муддатлари (Кирилл ёзувида)",
                [
                    "Жисмоний ва юридик шахсларнинг давлат органларига юборган электрон ариза ва шикоятлари рўйхатга олинган кундан эътиборан ўн беш кун ичида кўриб чиқилиши шарт. Барча мурожаатлар ягона электрон тизимда қайд этилади ва ижро назоратига олинади.",
                    "Агар масалани ҳал этиш учун қўшимча ўрганиш, текшириш ёки бошқа ташкилотлардан маълумот сўраш талаб этилса, кўриб чиқиш муддати раҳбар қарори билан бир ойгача узайтирилиши мумкин ва бу ҳақда мурожаатчига ёзма хабар берилади.",
                    "Таклифлар келиб тушган кундан бошлаб бир ой ичида ўрганиб чиқилади, қўшимча таҳлил талаб этиладиган ҳоллар бундан мустасно. Мурожаатчи ўз аризасининг ҳолатини махсус кузатув рақами орқали реал вақт режимида текшириши мумкин.",
                ],
            ),
        ],
    },
]


def _pick_unicode_font() -> tuple[str, str]:
    """Return a DejaVu/Arial Unicode font path supporting Uzbek Latin & Cyrillic."""
    candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/System/Library/Fonts/Supplemental/Arial Unicode.ttf",
        "/Library/Fonts/Arial Unicode.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
    ]
    for path in candidates:
        if Path(path).exists():
            return Path(path).stem, path
    return "helv", ""


def build_pdf(doc_spec: dict, output_path: Path) -> None:
    font_name, font_path = _pick_unicode_font()
    pdf = fitz.open()

    for page_idx, (heading, paragraphs) in enumerate(doc_spec["pages"], start=1):
        page = pdf.new_page(width=595, height=842)  # A4
        if font_path:
            page.insert_font(fontname="uzfont", fontfile=font_path)
            used_font = "uzfont"
        else:
            used_font = font_name

        # Running header (tests header-stripping logic too!)
        page.insert_text(
            (54, 42),
            doc_spec["header"],
            fontname=used_font,
            fontsize=9,
            color=(0.45, 0.45, 0.45),
        )
        page.draw_line((54, 49), (541, 49), color=(0.82, 0.85, 0.89), width=0.6)

        # Page heading
        y = 78.0
        heading_rect = fitz.Rect(54, y, 541, y + 48)
        page.insert_textbox(
            heading_rect,
            heading,
            fontname=used_font,
            fontsize=15,
            color=(0.08, 0.16, 0.35),
        )
        y += 46

        # Body paragraphs
        for para in paragraphs:
            est_lines = max(3, (len(para) // 68) + 2)
            box_height = est_lines * 18 + 12
            rect = fitz.Rect(54, y, 541, min(785, y + box_height))
            rc = page.insert_textbox(
                rect,
                para,
                fontname=used_font,
                fontsize=11,
                lineheight=1.45,
                color=(0.12, 0.14, 0.18),
            )
            # Estimate consumed vertical height cleanly
            if rc >= 0:
                used_h = box_height - rc
            else:
                used_h = box_height
            y += max(used_h, 48) + 14

        # Running footer with page number
        page.draw_line((54, 796), (541, 796), color=(0.82, 0.85, 0.89), width=0.6)
        page.insert_text(
            (54, 812),
            f"{doc_spec['header']} — {page_idx}-sahifa",
            fontname=used_font,
            fontsize=8.5,
            color=(0.45, 0.45, 0.45),
        )

    pdf.save(str(output_path), deflate=True)
    pdf.close()


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    for spec in DOCUMENTS:
        out = OUTPUT_DIR / spec["filename"]
        build_pdf(spec, out)
        print(f"Yaratildi: {out.name} ({len(spec['pages'])} sahifa)")


if __name__ == "__main__":
    main()
