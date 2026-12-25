# Race Photo Finder

Yarış fotoğraflarında seni göğüs numarandan, yüzünden ya da ikisinden birden bulan küçük bir araç.

[English](README.md)

Proje hâlâ geliştiriliyor. Drive linkinden arama sonuçlarına kadar her şey çalışıyor ama henüz düzgün bir değerlendirme yapmadım, o yüzden burada doğruluk sonucu yok. Sıradaki işim o.

## Neden yaptım

Patika koşularına ve yarı maratonlara katılıyorum. Her yarıştan sonra organizatörler birkaç bin fotoğrafı bir Google Drive klasörüne atıyor ve kendini bulmak için hepsine tek tek bakman gerekiyor. Üstelik her yarış klasörlerini kendine göre düzenliyor. Denediğim yarışlar şöyleydi:

- tek klasörde yaklaşık 1.400 fotoğraf
- üç ayrı linke bölünmüş bir yarış (expo, yarı maraton, karışık), toplam 1.200 civarı fotoğraf
- fotoğrafçı / gün / kontrol noktası diye iç içe giden klasörler, 79 klasörde yaklaşık 19.500 fotoğraf

Bu yüzden aracın birden fazla linkle, her derinlikteki klasörle başa çıkması ve sadece işine yarayan klasörleri (kendi mesafen, finiş gibi) seçmene izin vermesi gerekiyordu.

Sadece göğüs numarası yetmiyor. Numara su yeleğinin ya da yağmurluğun altında kalıyor, katlanıyor ya da okunamayacak kadar uzakta oluyor. Sadece yüz de yetmiyor: güneş gözlüğü, şapka, koşarken yere bakan kafalar. Ben ikisini birlikte kullanıyorum, biri tutarsa fotoğraf geliyor.

## Nasıl çalışıyor

```mermaid
flowchart LR
    A["Açık Drive linkleri"] --> B["Klasör ağacını listele<br/>(Drive API)"]
    B --> C["Klasörleri seç"]
    C --> D["2048px sürümü<br/>belleğe indir"]
    D --> E["EasyOCR<br/>göğüs numaraları"]
    D --> F["InsightFace<br/>yüzler + embedding"]
    E --> G[("SQLite")]
    F --> G
    H["Göğüs numarası"] --> I["Arama"]
    J["Selfie"] --> I
    G --> I --> K["Sonuçlar"]
```

İki kısım var. Tarama yavaş olanı ve her fotoğraf için bir kez çalışıyor: fotoğraf belleğe alınıyor, numaralar ve yüzler çıkarılıp SQLite'a kaydediliyor, sonra fotoğraf atılıyor. Diske hiçbir şey yazılmıyor.

Arama hızlı, istediğin kadar tekrarlayabilirsin. Numara aramak basit bir SQL sorgusu. Yüz için uygulama selfie'ni bir vektöre çeviriyor ve kayıtlı bütün yüzlerle tek bir numpy matris çarpımında karşılaştırıyor.

## Neler yapabiliyor

İki modu var. Yarış modu göğüs numarası ve yüzü birlikte kullanıyor. Normal mod sadece yüze bakıyor; düğün, gezi ya da herhangi bir etkinlik albümü için uygun. OCR'ı atladığı için tarama 2-3 kat daha hızlı.

Aynı anda birden fazla kişiyi arayabilirsin, mesela bir arkadaş grubunu ya da koşu kulübünü. Her kişinin kendi sekmesi oluyor, bir de herkesin aynı karede olduğu fotoğrafları gösteren "Birlikte" sekmesi var. Sonuçları orijinal fotoğraflardan oluşan bir ZIP olarak indirebiliyorsun.

Bunların dışında:

- aynı etkinlik için birden fazla Drive linki alabiliyor
- klasörleri fotoğrafçıya göre grupluyor ve anahtar kelimeyle toplu seçime izin veriyor. Türkçe karakter, boşluk ve tire fark etmiyor; `odul` yazınca `ÖDÜL TÖRENİ`, `21k` yazınca `21 K` bulunuyor
- her fotoğrafın neden eşleştiğini gösteriyor (numara, skoruyla birlikte yüz, ya da ikisi)
- başkasının fotoğrafında arka planda kalmışsan da buluyor
- aynı fotoğrafı iki kez taramıyor. Klasör seçimini değiştirebilir, taramayı yarıda kesebilirsin, kaldığı yerden devam ediyor. Normal modda taranmış bir fotoğraf yarış moduna geçince sadece OCR'dan geçiyor
- aramayı kesin bulduğu fotoğraflarla güçlendirebiliyor (query expansion): numara ve yüz birlikte tutuyorsa ya da yüz skoru çok yüksekse, o yüz selfie'nin yanına referans olarak ekleniyor. Yarış fotoğrafları birbirine selfie'den daha çok benzediği için farklı açı ve ışıktaki fotoğraflar da yakalanıyor. Ölçüm yapana kadar varsayılan olarak kapalı
- tarama sırasında ilerlemeyi, kalan süreyi ve hataları gösteriyor
- açık ve koyu tema var, bilgisayarının ayarını izliyor

## Tasarım kararları

Model eğitmedim. İlk aklıma gelen iki veri seti toplayıp bir yüz modeli ve bir rakam modeli eğitmekti, ama bu yanlış yaklaşım çıktı. Buradaki yüz tanıma open-set bir problem: model beni hiç görmedi ve binlerce koşucuyu kimse etiketlemedi. ArcFace embedding'leri ve bir benzerlik eşiği bunu doğrudan çözüyor. MNIST tarzı bir rakam modeli de işe yaramıyor, çünkü numaranın okunmadan önce kalabalık bir fotoğrafın içinde bulunması gerekiyor. Sonunda ayarlanacak tek şey birkaç eşik değeri kaldı.

Yüzler için InsightFace (ArcFace, `buffalo_l`) kullanıyorum, yandan çekimlerde ve hareket bulanıklığında dlib tabanlı `face_recognition`'dan daha iyi. Numaralar için EasyOCR'a sadece rakam okumasını söylüyorum, böylece O ile 0, I ile 1, S ile 5 karışmıyor.

PostgreSQL yerine SQLite seçtim. Tek kullanıcı var, yerelde çalışıyor ve yarış başına 15 bin civarı yüz var. Benzerlik araması zaten numpy'da yapılıyor. Veritabanı kodunun hepsi `database.py`'de, yani bir gün çok kullanıcılı bir servise dönerse pgvector'lü PostgreSQL'e geçmek tek dosyayı değiştirmek demek.

Drive'a bir API anahtarıyla bağlanıyorum. Anahtar herhangi bir açık klasörü okuyabiliyor ve sadece uygulamayı çalıştıran kişinin bir kez ayarlaması yetiyor. OAuth sadece özel dosyalar için gerekli ve onu kullanan herkese açık uygulamalardan Google güvenlik incelemesi istiyor. `gdown` ile kazıma ise klasör başına 50 dosya civarında takılıyor.

Orijinal yerine 2048 piksellik sürümü indiriyorum. Modeller zaten 2048 pikselden fazlasına bakmıyor. Drive her fotoğrafın küçük bir sürümünü hazır tutuyor; ölçtüğümde fotoğraf başına yaklaşık 6 kat daha az veri çıktı (0.82 MB'a karşı 5.15 MB). Küçük sürüm yoksa orijinal iniyor.

Ham sonuçları saklıyorum. OCR okumaları güven eşiği olmadan, yüzler 20 piksele kadar kaydediliyor. Eşikler sadece arama sırasında uygulanıyor, yani ayarlarla oynamak hiçbir zaman yeniden tarama gerektirmiyor.

Arama VE değil VEYA mantığıyla çalışıyor. Kendi fotoğraflarından birini kaçırmak, fazladan bir yabancı görmekten daha kötü, yani burada recall precision'dan önemli. Hem numarası hem yüzü tutan fotoğraflar en üstte listeleniyor.

Değerlendirmeyi yaptığımda dev/test bölmesi yarışa göre olacak. Aynı yarışın fotoğraflarında ışık, kıyafet ve seri çekimler ortak, rastgele bölersem veri sızar.

## Karşılaştığım sorunlar

İndirme yavaştı. Her adımı ayrı ayrı ölçtüğümde fotoğrafları tek tek indirmenin (fotoğraf başına 1.2 sn kadar) en yavaş kısım olduğunu gördüm. Artık bir thread havuzu, mevcut fotoğraf işlenirken sıradakileri indiriyor ve süre 0.15 sn civarına indi. Bellekte bekleyen fotoğraf sayısının bir sınırı var, hızlı bir bağlantı RAM'i dolduramıyor.

Sadece Streamlit'te çıkan bir `database is locked` hatası yaşadım. Bir tarama fotoğraf başına 6.7 sn ile sürünüyordu ve hiçbir şey kaydetmiyordu. Meğer Python'un `sqlite3` modülü yazmadan önce sessizce bir transaction açıyor ve commit edilene kadar kilidi tutuyormuş. Streamlit her yenilemede yeni bir bağlantı açıyor, eskiler de açık kalıyor. Önceki bir yenilemeden kalan unutulmuş transaction her yazmayı 5 saniyelik zaman aşımına kadar bekletiyordu. Hatalar sadece tarama bitince gösterildiği için bir süre kimse fark etmedi. Test betiklerimde hiç çıkmadı, çünkü orada tek bağlantı vardı. Autocommit modu, sadece yazma işlemlerinin etrafında açılan transaction'lar ve WAL ile düzelttim. Artık kilidi yeniden üreten bir test var ve hatalar tarama sırasında ekrana geliyor.

Bir şeyi düzeltirken başka bir şeyi bozdum. Arka plandaki küçük yüzleri yakalamak için yüz bulucunun girdi boyutunu 640'tan 1024'e çıkardım, bu sefer yakın çekim selfie'lerde yüz bulamamaya başladı, çünkü yüz o ölçek için fazla büyüktü. Şimdi iki ölçekte bakıyor (yakın çekimler için 128, uzaktakiler için 1024) ve bu tekrar olmasın diye gerçek modeli yakın çekim bir fotoğrafta çalıştıran bir test var.

SQLite'ın parametre sınırına takıldım. `WHERE id IN (...)` 32 bin değeri aşınca çalışmıyor, tek bir yarışta ise 20 bine yakın fotoğraf vardı. Seçili ID'ler artık geçici bir tabloya yazılıp join ediliyor. 40 bin ID ile denedim.

Birkaç küçük sorun daha oldu. Streamlit'te bir açılır panel her tıklamada kapanıyordu, çünkü başlığında bir sayaç vardı ve Streamlit widget'ları etiketlerinden tanıyor. Aynısı sonra örnek metni moda göre değişen bir yazı kutusunda tekrar çıktı, mod değişince yazdığın siliniyordu. İkisini de sabit bir `key` vererek çözdüm. Kalan süre başta 4 saat gösteriyordu, çünkü model yükleme süresi de hesaba giriyordu; artık modeller sayaç başlamadan yükleniyor ve tahmin son 30 fotoğrafa göre yapılıyor. Bir de iki Unicode sürprizi: `str.lower()` Türkçe İ ve ı harflerini yanlış çeviriyor, Drive da bazı dosya adlarını NFD biçiminde döndürüyor.

## Gizlilik

Selfie'ler hiçbir zaman kaydedilmiyor. Bellekte işleniyor ve aramadan sonra atılıyor.

Yüz embedding'leri KVKK ve GDPR'a göre biyometrik veri sayılıyor. Bu yüzden indeks benim bilgisayarımda kalıyor ve `.gitignore`'da. Bu repoda hiçbir koşucunun fotoğrafı ya da embedding'i yok.

Uygulama sadece herkese açık Drive klasörlerini okuyor ve API anahtarı sadece Drive API ile sınırlı.

## Kurulum

Python 3.12 ve Drive API'si açık bir Google Cloud API anahtarı gerekiyor. NVIDIA ekran kartı OCR'ı hızlandırır ama CPU ile de çalışır sistem  çok  şart değil.

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements-local.txt     # PyTorch da kuruluyor, birkaç GB

mkdir -p .streamlit
echo 'GOOGLE_API_KEY = "anahtarin"' > .streamlit/secrets.toml   # git'e girmiyor

streamlit run app.py
```

Anahtar almak için [Google Cloud Console](https://console.cloud.google.com)'da bir proje oluştur, Google Drive API'yi etkinleştir, sonra Credentials kısmından bir API anahtarı oluştur. Anahtarı sadece Drive API ile sınırlamak iyi olur.

OCR ve yüz modelleri (yaklaşık 400 MB) ilk taramada iniyor.

Testleri çalıştırmak için:

```bash
pytest    # gerçek yüz modeli gerektiren testler, model henüz inmemişse atlanıyor
```

### Komut satırı

Uzun taramalar için tarayıcıyı açık tutmak gerekmiyor. CLI uygulamayla aynı indeksi kullanıyor, terminalde taranan fotoğraflar uygulamada da taranmış görünüyor.

```bash
python -m photo_finder scan <drive linki> [<link> ...] --mode race --folders 21k,finish
python -m photo_finder search --bib 1234 --selfie ben.jpg --download sonuclar/
python -m photo_finder stats --selfie ben.jpg --source efes
python -m photo_finder sources
```

Her Drive linki, arayüzde ya da `scan` ile listelendiği anda kaydediliyor, hangi fotoğrafların o linkten geldiğiyle birlikte. `sources` kayıtlı linkleri ve her birinin ne kadarının tarandığını gösteriyor, arayüz de bunları link kutusunun altında listeliyor ve tek tıkla tekrar eklenebiliyorlar. `--source` ile `search` ve `stats` tek bir yarışla sınırlanabiliyor. Bu numara aramasında önemli, çünkü aynı numara her yarışta başka bir koşucunun.

`search` ve `stats` doğrudan indeksle çalışıyor, Drive linklerini tekrar istemiyor. `stats` kaç yüz ve numara okuması olduğunu, en çok fotoğrafta görülen numaraları (genelde koşucu değil, afiş) ve selfie verilirse benzerlik skorlarının nasıl dağıldığını gösteriyor. Bu sonuncusu eşik seçerken işe yarıyor. Tarama Ctrl+C ile durdurulabilir, tekrar çalıştırınca kaldığı yerden devam ediyor. Arka planda çalışsın istersen: `nohup python -m photo_finder scan <link> > tarama.log 2>&1 &`.

## Proje yapısı

```
app.py                  Streamlit arayüzü
pages/1_Etiketle.py     değerlendirme için etiketleme sayfası
photo_finder/
├── config.py           yollar, eşikler, model ayarları
├── download.py         Drive klasörlerini listeleme ve belleğe indirme
├── images.py           resim okuma (EXIF yönü, küçültme)
├── bibs.py             EasyOCR ile numara okuma
├── faces.py            yüz bulma, embedding, benzerlik
├── database.py         SQLite indeksi
├── indexer.py          önden indirmeli tarama
├── search.py           numara / yüz araması ve sıralama
├── folders.py          klasör gruplama ve anahtar kelime eşleştirme
├── cli.py              terminalden tarama / arama / istatistik
├── stats.py            indeks ve skor istatistikleri
├── labels.py           etiket dosyaları ve etiketlenecek fotoğraf havuzu
├── ui.py               iki sayfanın ortak Streamlit yardımcıları
└── evaluate.py         precision/recall ve eşik seçimi (henüz yazılmadı)
tests/
```

## Nasıl hızlandırılabilir

Benim dizüstümde (RTX 5060, 32 çekirdek) tarama yarış modunda fotoğraf başına 1.5 sn, normal modda 0.6 sn sürüyor. 5.000 yarış fotoğrafı için bu kabaca iki saat demek, epey uzun. Bu yüzden bir şeyi değiştirmeden önce ölçmeye zaman ayırdım.

İki şey işe yaradı. Drive klasörlerini paralel listelemek 79 klasörü 65 saniyeden 12 saniyeye indirdi. Gerekmediğinde OCR'ı atlamak da iş yapıyor.

Denediklerimin çoğu ise işe yaramadı. OCR'ı GPU'da, yüz tespitini CPU'da aynı anda çalıştırmak tek başına ölçünce umut vericiydi ama gerçek akışta hiçbir şey değiştirmedi. İki üç fotoğrafı paralel işlemek, her birine ayrı OCR modeli vererek, hiç avantaj sağlamadı hatta daha kötü yaptı  (önce 1.63 sn, sonra 1.70-1.77 sn). GPU %10-20'de beklerken 32 çekirdeğin hepsi doluydu, yani darboğaz GPU değil modellerin etrafındaki CPUdan kaynaklı olan bir şey diye bir çıkarım yaptım. ONNX Runtime ve PyTorch thread sayılarıyla oynamak ölçüm hatasının ötesine geçmedi. OCR'ın metin aradığı resmi küçültmek (`canvas_size`) OCR'ı 2-4 kat hızlandırdı ama numaraların %20-35'ini kaçırdı; fotoğraf tanımlama ihtimalini kaybetmektense  daha uzun beklemeyi tercih ediyorum.



## Kullanılanlar

Python, Streamlit, InsightFace, ONNX Runtime, EasyOCR, PyTorch, OpenCV, NumPy, SQLite, Google Drive API, pytest

## Lisans

[MIT](LICENSE)
