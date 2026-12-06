# YouTube Trend Agent: Baştan Sona Uygulama ve Entegrasyon Rehberi

Bu doküman, projeyi tek başına çalışan Streamlit demosundan, başka bir YouTube video generator uygulamasının içine gömülebilen bir component/agent haline getirmek için izlenecek yolu tanımlar.

## 1. Hedef mimari

Önerilen akış:

```text
YouTube Generator Uygulaması
        |
        v
 TrendAgent (uygulama içi sınır)
        |
  +-----+------------------+
  |                        |
  v                        v
TrendSource             RecommendationEngine
(YouTube API/cache)     (TF-IDF veya SBERT)
  |                        |
  +-----------+------------+
              v
     Normalize edilmiş video tablosu
              |
              v
   Generator prompt/context katmanı
```

`TrendAgent` Streamlit, HTTP framework veya veritabanı bilmez. Host uygulama isterse kendi cache, retry, gözlemleme ve kimlik doğrulama katmanını `fetcher` olarak enjekte eder. Streamlit arayüzü yalnızca kullanıcı arayüzüdür; iş mantığının sahibi değildir.

## 2. Önceliklendirilmiş TODO

### P0 — Kullanılabilir temel

- [x] `TrendAgent` ile Streamlit’ten bağımsız component API’si oluştur.
- [x] `TRENDING_CSV` ve `.env.example` eksiklerini düzelt.
- [x] Sıfır benzerlikli kayıtların `top-k` sonucundan yanlışlıkla kaybolmasını düzelt.
- [x] Agent için enjeksiyonlu fetcher ve temel unit testleri ekle.
- [x] Çekirdek bağımlılıkları `pyproject.toml` ile installable hale getir; testleri çalıştır.
- [ ] YouTube API anahtarını gerçek bir secret manager veya host uygulama config’i üzerinden ver.

### P1 — Generator uygulamasına entegrasyon

- [ ] Host uygulamanın veri modeline karşı bir adapter yaz (`VideoRecord` → agent DataFrame veya DTO).
- [ ] Agent çıktısını generator prompt context şemasına dönüştür.
- [x] Retry ve disk cache primitive’lerini component sınırına ekle; dağıtık cache’i host uygulamaya bırak.
- [x] Her recommendation sonucuna `source`, `algorithm` ve `score` metadata’sı ekle.
- [ ] Üretim kodunda SBERT’i opsiyonel feature olarak aç; model indirme/cache davranışını kontrol et.

### P2 — Kalite ve ölçek

- [ ] TF-IDF ve SBERT sonuçlarını ortak `Recommendation` DTO’sunda birleştir.
- [ ] Dil/ülke/kategori/ süre filtreleri ekle.
- [ ] Duplicate video ve duplicate channel cezalandırması ekle.
- [ ] Recommendation kalite metrikleri ve offline değerlendirme veri seti oluştur.
- [ ] Büyük veri için similarity matrisini tamamen belleğe almak yerine approximate nearest-neighbor yaklaşımını değerlendir.

### P3 — Operasyon

- [ ] FastAPI veya mevcut generator uygulamasının native service interface’ine adapter ekle.
- [ ] Structured logging, metrics ve tracing ekle.
- [x] Docker healthcheck ve CI pipeline ekle.
- [ ] API kota/secret hataları için alarm ve fallback davranışı tanımla.

## 3. Yerel kurulum

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
cp .env.example .env
# .env içine YOUTUBE_API_KEY değerini yaz
pytest -q
streamlit run src/app.py
```

`YOUTUBE_API_KEY`, YouTube Data API v3 erişimi olan bir key olmalıdır. `.env` dosyası repoya commit edilmemelidir.

## 4. Component kullanımı

Host uygulama `src` klasörünü Python path’ine eklediğinde:

```python
from trend_agent import (
    CachedFetcher,
    DiskTrendCache,
    RetryingFetcher,
    TrendAgent,
    TrendAgentConfig,
)
from youtube_api import fetch_trending

fetcher = CachedFetcher(
    RetryingFetcher(fetch_trending),
    DiskTrendCache("./cache", ttl_seconds=900),
)

agent = TrendAgent(
    TrendAgentConfig(
        region_code="TR",
        max_results=50,
        use_sbert=False,
    ),
    fetcher=fetcher,
)

videos = agent.fetch()
recommendations = agent.recommend(videos, selected_index=0, k=10)
```

Framework bağımsız JSON payload adapter’ı da kullanılabilir:

```python
from trend_agent import recommend_from_payload

response = recommend_from_payload({
    "region_code": "TR",
    "videos": video_records,
    "selected_index": 0,
    "k": 10,
})
```

Host uygulama kendi cache veya veri kaynağını kullanacaksa:

```python
def fetch_from_host_cache(region_code: str, max_results: int):
    return host_cache.get_or_fetch(region_code, max_results)

agent = TrendAgent(fetcher=fetch_from_host_cache)
```

Bu sayede agent’ın YouTube API çağrısı host uygulamanın dışına taşmaz; fakat recommendation algoritması yeniden kullanılabilir kalır.

## 5. Generator uygulamasına aktarılacak context

Generator’a tüm DataFrame’i vermek yerine kontrollü ve küçük bir context önerilir:

```python
context = [
    {
        "title": row.title,
        "channel": row.channel_title,
        "views": int(row.view_count or 0),
        "published_at": row.published_at,
        "similarity_score": float(row.score),
        "url": row.youtube_url,
    }
    for row in recommendations.itertuples()
]
```

Generator prompt’unda bu verileri “ilham/trend sinyali” olarak kullanmak gerekir; doğrudan içerik kopyalama kaynağı olarak kullanılmamalıdır. Başlık, açıklama ve senaryo üretiminde telif, tekrar ve platform politikaları ayrıca değerlendirilmelidir.

## 6. Üretime geçiş kriterleri

Component şu koşullar sağlanmadan production-ready kabul edilmemelidir:

1. Temiz ortamda testler geçiyor.
2. YouTube API başarısız olduğunda cache/fallback davranışı tanımlı.
3. API key loglara yazılmıyor.
4. Aynı video ve aynı kanal tekrarları kontrol ediliyor.
5. Recommendation kalitesi örnek veri seti üzerinde ölçülüyor.
6. Host generator uygulaması agent’ı UI olmadan çağırabiliyor.

## 7. Bu sürümün doğrulama durumu

Yerel doğrulamada:

- `pytest -q`: 7 test başarılı.
- `python -m compileall -q src tests`: başarılı.
- `python -m pip check`: kırık bağımlılık yok.
- `pip install -e . --no-deps`: editable package kurulumu başarılı.
- Editor diagnostics: kaynak ve test klasörlerinde hata yok.

Henüz otomatik olarak doğrulanamayan dış bağımlılıklar:

- Gerçek YouTube API key ile canlı kota/istek davranışı.
- Streamlit’in tarayıcı arayüzü.
- SBERT modelinin ilk indirme ve üretim makinesindeki bellek tüketimi.
- GitHub Actions’ın uzak runner üzerindeki gerçek sonucu.

Bu dört madde kod hatası değil, dış servis/çalışma ortamı doğrulamasıdır; production geçişinde ayrıca çalıştırılmalıdır.
