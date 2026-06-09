# 🔥 Amazon CTR Heatmap

Genera heatmap di attenzione visiva e score CTR per qualsiasi pagina di ricerca Amazon, basato su comportamenti reali, pricing, badge, stelle, recensioni e analisi visiva CV delle immagini prodotto.

## ▶️ Come usarlo (zero installazione)

1. Vai su **[Actions → Generate Amazon CTR Heatmap](../../actions/workflows/generate_heatmap.yml)**
2. Clicca **"Run workflow"**
3. Digita la keyword (es: `vitamina d`, `collana da donna`, `cuffie bluetooth`)
4. Scegli il marketplace (default: `amazon.it`)
5. Clicca il bottone verde **"Run workflow"**
6. Aspetta ~3-5 minuti
7. Scarica il file **`amazon_heatmap_report.html`** dagli artifact

> Il report si apre nel browser — nessun programma aggiuntivo necessario.

---

## 📊 Cosa mostra il report

- **Heatmap overlay** sulla pagina reale (slider opacità)
- **Badge CTR** su ogni prodotto con rank (#1, #2…) e score colorato
- **Badge viola AD** sui banner Sponsored Brands
- **Tabella Top 10** con breakdown per fattore

### Modello CTR (9 fattori)

| Fattore | Peso | Descrizione |
|---|---|---|
| Posizione | 28% | F-pattern + scroll decay |
| Keyword match | 8% | Keyword cercata presente nel titolo |
| Stelle | 13% | Rating prodotto |
| Recensioni | 9% | Volume logaritmico normalizzato |
| Sconto | 11% | % risparmio rispetto al prezzo originale |
| Badge | 10% | Scelta Amazon, Bestseller, Coupon... |
| Visuale | 11% | Analisi CV: nitidezza, colore, lifestyle |
| Prezzo relativo | 7% | Prezzo vs mediana categoria |
| Prime | 3% | Disponibilità consegna Prime |

---

## 💻 Uso locale

```bash
# Installa dipendenze
pip3 install -r requirements.txt
python3 -m playwright install chromium

# Esegui
python3 amazon_heatmap.py "https://www.amazon.it/s?k=vitamina+d"

# Più URL in una volta
python3 amazon_heatmap.py \
  "https://www.amazon.it/s?k=vitamina+d" \
  "https://www.amazon.it/s?k=omega+3"
```

Richiede Python 3.9+.

---

## 📁 Struttura repo

```
├── amazon_heatmap.py          # Tool principale
├── requirements.txt           # Dipendenze Python
└── .github/workflows/
    └── generate_heatmap.yml   # GitHub Actions workflow
```

---

## ⚠️ Note

- Il report viene conservato **30 giorni** come GitHub artifact
- Ogni run usa ~3-5 minuti di GitHub Actions (gratuiti per repo pubblici)
- Amazon può mostrare risultati diversi in base alla geolocalizzazione del server
