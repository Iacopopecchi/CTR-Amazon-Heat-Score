#!/usr/bin/env python3
"""
Amazon.it CTR Heatmap Tool - v11
Nuovo fattore: keyword match nel titolo (estratta dall'URL, es. ?k=vitamina+d)
Uso: python3 amazon_heatmap.py "https://www.amazon.it/s?k=vitamina+d"
"""

from __future__ import annotations
import sys, base64, math, time, urllib.request, unicodedata
from io import BytesIO
from urllib.parse import urlparse, parse_qs
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter
from PIL import Image, ImageDraw, ImageFont
import matplotlib
matplotlib.use("Agg")
import matplotlib.cm as cm

try:
    import cv2
except ImportError:
    sys.exit("pip3 install opencv-python-headless")
try:
    from playwright.sync_api import sync_playwright, TimeoutError as PWTimeout
except ImportError:
    sys.exit("pip3 install playwright && python3 -m playwright install chromium")

# ── Modello CTR ───────────────────────────────────────────────────────────────

WEIGHTS = {
    "position":  0.28,  # ridotto da 0.34 per fare spazio a keyword
    "keyword":   0.08,  # NUOVO: match parola chiave nel titolo
    "rating":    0.13,
    "reviews":   0.09,
    "discount":  0.11,  # ridotto da 0.13
    "price_rel": 0.07,
    "badge":     0.10,  # ridotto da 0.11
    "prime":     0.03,
    "visual":    0.11,  # aumentato da 0.10
}
ELEMENT_WEIGHTS = {
    "image": 0.35, "badge": 0.20, "price": 0.18,
    "rating": 0.12, "title": 0.10, "cta": 0.05,
}

def normalize_text(s):
    """Rimuove accenti e porta a lowercase per confronto robusto."""
    return ''.join(c for c in unicodedata.normalize('NFD', s.lower())
                   if unicodedata.category(c) != 'Mn')

def extract_keyword(url):
    """Estrae la keyword di ricerca dall'URL Amazon (?k=...)."""
    try:
        params = parse_qs(urlparse(url).query)
        raw = params.get('k', [''])[0].replace('+', ' ').strip()
        return normalize_text(raw) if raw else ''
    except:
        return ''

def score_keyword(title, keyword):
    """
    Quanto il titolo copre la keyword cercata.
    - Tutte le parole presenti → 1.0
    - Match parziale → proporzionale (con bonus exact match)
    - Nessuna parola → 0.1 (penalità leggera, non zero)
    """
    if not keyword or not title:
        return 0.5  # neutro se keyword non disponibile
    title_norm = normalize_text(title)
    words = [w for w in keyword.split() if len(w) > 1]  # ignora parole tipo "d" da sola
    if not words:
        return 0.5
    matches = sum(1 for w in words if w in title_norm)
    ratio = matches / len(words)
    # Bonus se la keyword completa appare in sequenza nel titolo
    if keyword in title_norm:
        return 1.0
    if ratio >= 1.0: return 0.95
    if ratio >= 0.75: return 0.75
    if ratio >= 0.50: return 0.55
    if ratio >= 0.25: return 0.35
    return 0.10

def score_position(row, col, n_cols):
    return math.exp(-row*0.40)*(1.0-(col/max(n_cols-1,1))*0.30)
def score_rating(s):
    if s is None: return 0.5
    return 1.0 if s>=4.5 else 0.80 if s>=4.0 else 0.55 if s>=3.5 else 0.30
def score_reviews(c, m):
    return 0.0 if not c or not m else math.log(c+1)/math.log(m+1)
def score_discount(p):
    return 0.0 if not p or p<=0 else min(p/60,1.0)
def score_price_relative(p, med):
    if not p or not med: return 0.5
    r=p/med
    return 1.0 if r<=0.6 else 0.80 if r<=0.85 else 0.60 if r<=1.0 else 0.40 if r<=1.3 else 0.20
def score_badge(badges):
    s,b=0.0,[x.lower() for x in badges]
    if any("bestseller" in x for x in b): s+=0.70
    if any("choice" in x or "scelta" in x for x in b): s+=0.60
    if any("coupon" in x or "buono" in x for x in b): s+=0.45
    if any("sponsor" in x for x in b): s+=0.20
    if any("offerta" in x or "limited" in x for x in b): s+=0.35
    return min(s,1.0)
def compute_ctr_score(p, max_rev, med_price, row, col, n_cols, keyword=""):
    f={
        "position": score_position(row,col,n_cols),
        "keyword":  score_keyword(p.get("title",""), keyword),
        "rating":   score_rating(p.get("stars")),
        "reviews":  score_reviews(p.get("reviews"),max_rev),
        "discount": score_discount(p.get("discount_pct")),
        "price_rel":score_price_relative(p.get("price"),med_price),
        "badge":    score_badge(p.get("badges",[])),
        "prime":    1.0 if p.get("has_prime") else 0.0,
        "visual":   p.get("visual_score",0.5),
    }
    return {"total":sum(WEIGHTS[k]*v for k,v in f.items()),"factors":f}

# ── Analisi visiva CV ─────────────────────────────────────────────────────────

def analyze_image(url):
    if not url: return {"score":0.5,"metrics":{}}
    try:
        req=urllib.request.Request(url,headers={"User-Agent":"Mozilla/5.0"})
        with urllib.request.urlopen(req,timeout=5) as r: data=r.read()
        pil=Image.open(BytesIO(data)).convert("RGB").resize((200,200),Image.LANCZOS)
        np_img=np.array(pil); cv_img=cv2.cvtColor(np_img,cv2.COLOR_RGB2BGR)
    except: return {"score":0.5,"metrics":{}}
    gray=cv2.cvtColor(cv_img,cv2.COLOR_BGR2GRAY)
    sharpness=min(cv2.Laplacian(gray,cv2.CV_64F).var()/500.0,1.0)
    contrast=min(gray.std()/128.0,1.0)
    R,G,B=np_img[:,:,0].astype(float),np_img[:,:,1].astype(float),np_img[:,:,2].astype(float)
    rg,yb=R-G,0.5*(R+G)-B
    cf=math.sqrt(rg.std()**2+yb.std()**2)+0.3*math.sqrt(rg.mean()**2+yb.mean()**2)
    colorfulness=min(cf/100.0,1.0)
    hsv=cv2.cvtColor(cv_img,cv2.COLOR_BGR2HSV)
    white_ratio=float(((hsv[:,:,1]<30)&(hsv[:,:,2]>220)).sum())/40000
    lifestyle=0.4+(1.0-white_ratio)*0.5
    brightness=gray.mean()/255.0
    bright_score=max(1.0-abs(brightness-0.6)*2,0.2)
    sal_conc=0.5; sal_map=None
    try:
        sal=cv2.saliency.StaticSaliencySpectralResidual_create()
        ok,sm=sal.computeSaliency(cv_img)
        if ok:
            sm=(sm*255).astype(np.uint8).astype(float)
            mx=sm.max()
            if mx>0:
                sm/=mx; flat=sm.flatten(); top=np.sort(flat)[::-1]
                sal_conc=float(top[:int(len(flat)*0.10)].sum()/max(top.sum(),1e-6))
                sal_map=sm
    except: pass
    score=min(max(sharpness*0.25+contrast*0.20+colorfulness*0.25+
                  lifestyle*0.15+bright_score*0.10+sal_conc*0.05,0.0),1.0)
    return {"score":score,"saliency_map":sal_map,
            "metrics":{"sharpness":round(sharpness,2),"colorfulness":round(colorfulness,2),
                       "lifestyle":round(lifestyle,2),"brightness":round(brightness,2)}}

def analyze_all_images(products):
    for i,p in enumerate(products):
        res=analyze_image(p.get("img_url",""))
        p["visual_score"]=res["score"]; p["visual_metrics"]=res["metrics"]
        p["saliency_map"]=res.get("saliency_map")
        print(f"  [{i+1}/{len(products)}] visual={res['score']:.2f}",flush=True)

# ── Badge CTR overlay ─────────────────────────────────────────────────────────

def score_color(s):
    if s>=0.70: return (34,197,94,230)
    if s>=0.55: return (234,119,34,230)
    return (220,38,38,230)

def draw_badge(draw, bx, by, rank_label, score, font_big, color):
    W2,H2=78,42
    draw.rectangle([bx,by,bx+W2,by+H2],fill=(10,10,10,210),outline=color[:3]+(255,),width=2)
    draw.text((bx+5,by+4), rank_label, font=font_big, fill=(255,255,255,255))
    draw.text((bx+34,by+4), f"{score:.2f}", font=font_big, fill=color[:3]+(255,))
    bx1,bx2,by_bar=bx+5,bx+W2-5,by+H2-11
    draw.rectangle([bx1,by_bar,bx2,by_bar+6],fill=(40,40,40,180))
    bar_len=int((bx2-bx1)*score)
    if bar_len>0:
        draw.rectangle([bx1,by_bar,bx1+bar_len,by_bar+6],fill=color[:3]+(210,))

def build_score_overlay(page_data, scores):
    W,H=page_data["screenshot"].size
    overlay=Image.new("RGBA",(W,H),(0,0,0,0))
    draw=ImageDraw.Draw(overlay)
    try:
        font_big=ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc",14)
    except:
        font_big=ImageFont.load_default()

    prods=page_data["products"]
    ranked_indices=sorted(range(len(prods)),key=lambda i:-scores[i]["total"])
    rank_by_idx={orig:rank+1 for rank,orig in enumerate(ranked_indices)}

    for idx,(prod,sc) in enumerate(zip(prods,scores)):
        b=prod["bbox"]
        bx=max(int(b["x"])+4,2); by=max(int(b["y"])+4,2)
        if bx+78>W or by+42>H: continue
        rank=rank_by_idx.get(idx,"-")
        draw_badge(draw,bx,by,f"#{rank}",sc["total"],font_big,score_color(sc["total"]))

    # Badge SB in alto a destra del banner
    for sb in page_data.get("sb_banners",[]):
        b=sb["bbox"]
        score_sb=0.95 if sb.get("is_top") else 0.65
        bx=min(int(b["x"]+b["w"])-84, W-80); bx=max(bx,2)
        by=max(int(b["y"])+6,2)
        if by+42>H: continue
        draw_badge(draw,bx,by,"AD",score_sb,font_big,(168,85,247,230))

    return overlay

# ── JS estrattori ─────────────────────────────────────────────────────────────

JS_EXTRACT = """
() => {
  function bbox(el){
    if(!el)return null;
    const r=el.getBoundingClientRect();
    if(r.width===0&&r.height===0)return null;
    return{x:r.left,y:r.top+window.scrollY,w:r.width,h:r.height};
  }
  const out=[];
  document.querySelectorAll('[data-component-type="s-search-result"]').forEach(card=>{
    const cb=bbox(card);if(!cb)return;
    const tEl=card.querySelector('h2 a span,h2 span');
    const title=tEl?tEl.innerText.trim():'';
    let stars=null;
    const sEl=card.querySelector('.a-icon-star-small .a-icon-alt,.a-icon-star .a-icon-alt');
    if(sEl){const m=sEl.innerText.match(/([\d,\.]+)/);if(m)stars=parseFloat(m[1].replace(',','.'))}
    let reviews=null;
    card.querySelectorAll('.a-size-base').forEach(el=>{
      const t=el.innerText.replace(/[^\d]/g,'');
      if(t.length>1&&reviews===null){const n=parseInt(t);if(n>10)reviews=n;}
    });
    let price=null;
    const pEl=card.querySelector('.a-price .a-offscreen');
    if(pEl){const m=pEl.innerText.match(/([\d]+[,\.][\d]+)/);if(m)price=parseFloat(m[1].replace(',','.'))}
    let orig=null;
    const oEl=card.querySelector('.a-text-price .a-offscreen');
    if(oEl){const m=oEl.innerText.match(/([\d]+[,\.][\d]+)/);if(m)orig=parseFloat(m[1].replace(',','.'))}
    let disc=null;
    if(price&&orig&&orig>price)disc=Math.round((1-price/orig)*100);
    const dEl=card.querySelector('.a-badge-text,.s-badge-text');
    if(dEl){const dm=dEl.innerText.match(/-(\d+)%/);if(dm&&!disc)disc=parseInt(dm[1]);}
    const has_prime=!!card.querySelector('.a-icon-prime,[aria-label="Prime"]');
    const badges=[];
    card.querySelectorAll('.a-badge-label,.s-badge-text,.a-badge-text,.s-label-popover-default,.s-sponsored-label-text,.puis-badge-pill-text').forEach(el=>{
      const t=el.innerText.trim();if(t)badges.push(t);
    });
    const imgEl=card.querySelector('img.s-image');
    out.push({
      type:'product',asin:card.getAttribute('data-asin')||'',
      title,bbox:cb,stars,reviews,price,orig_price:orig,
      discount_pct:disc,has_prime,badges,
      img_url:imgEl?imgEl.src:'',
      elements:{
        image: bbox(imgEl),
        badge: bbox(card.querySelector('.a-badge,.puis-badge-pill,.s-label-popover-default,[data-component-type="s-status-badge-component"]')),
        price: bbox(card.querySelector('.a-price,.a-price-whole')),
        rating:bbox(card.querySelector('.a-icon-star-small,.a-icon-star,.s-underline-link-text')),
        title: bbox(tEl),
        cta:   bbox(card.querySelector('.a-button-primary,.s-add-to-cart-button')),
      }
    });
  });
  return out;
}
"""

# v10: SB riconosciuto per LARGHEZZA (>600px) invece di assenza di s-search-result
# Questo distingue il carousel SB (800px wide) dai wrapper singoli di prodotto (200px)
JS_EXTRACT_SB = """
() => {
  function bbox(el){
    if(!el)return null;const r=el.getBoundingClientRect();
    if(r.width===0&&r.height===0)return null;
    return{x:r.left,y:r.top+window.scrollY,w:r.width,h:r.height};
  }
  const out=[];const seen=new Set();
  ['[data-component-type="s-impression-logger"]','.s-desktop-sponsored-banner',
   '[cel_widget_id*="SPONSORED_BRANDS"]','[data-cel-widget*="SPONSORED_BRANDS"]'].forEach(sel=>{
    document.querySelectorAll(sel).forEach(el=>{
      if(el.getAttribute('data-component-type')==='s-search-result')return;
      if(!el.querySelector('img'))return;
      const box=bbox(el);
      // Chiave: il carousel SB occupa tutta la larghezza (>600px), un wrapper prodotto no
      if(!box||box.h<80||box.w<600)return;
      const key=el.outerHTML.substring(0,80);if(seen.has(key))return;seen.add(key);
      const hEl=el.querySelector('h2,h3,.a-size-medium,.a-size-large');
      const sub={};
      const logoEl=el.querySelector('img[src*="logo"],img:first-of-type');
      if(logoEl)sub.logo=bbox(logoEl);
      if(hEl)sub.headline=bbox(hEl);
      const pimgs=[];
      el.querySelectorAll('img.s-image,li img,.a-carousel-card img').forEach(img=>{
        const b=bbox(img);if(b&&b.w>40)pimgs.push(b);
      });
      if(pimgs.length)sub.products=pimgs;
      out.push({type:'sponsored_brand',headline:hEl?hEl.innerText.trim():'Sponsored Brands',
                bbox:box,elements:sub,is_top:box.y<500});
    });
  });
  return out;
}
"""

# Cattura sponsored product carousel mid-listing ("Visualizzati di frequente", "Sponsorizzato")
# che NON sono s-search-result ma contengono prodotti con data-asin
JS_EXTRACT_BELTS = """
() => {
  function bbox(el){
    if(!el)return null;
    const r=el.getBoundingClientRect();
    if(r.width===0&&r.height===0)return null;
    return{x:r.left,y:r.top+window.scrollY,w:r.width,h:r.height};
  }
  // Posizioni già occupate da s-search-result (evitiamo sovrapposizione geometrica)
  const knownRects=[];
  document.querySelectorAll('[data-component-type="s-search-result"]').forEach(el=>{
    const r=el.getBoundingClientRect();
    if(r.width>0)knownRects.push({x:r.left,y:r.top+window.scrollY,w:r.width,h:r.height});
  });
  function overlaps(cb){
    for(const k of knownRects){
      const ox=Math.max(0,Math.min(cb.x+cb.w,k.x+k.w)-Math.max(cb.x,k.x));
      const oy=Math.max(0,Math.min(cb.y+cb.h,k.y+k.h)-Math.max(cb.y,k.y));
      if(ox*oy > cb.w*cb.h*0.5) return true; // >50% overlap → già catturato
    }
    return false;
  }

  const out=[];
  const seen=new Set();
  document.querySelectorAll('[data-asin]').forEach(card=>{
    const asin=card.getAttribute('data-asin');
    if(!asin)return;
    if(card.getAttribute('data-component-type')==='s-search-result')return;
    const imgEl=card.querySelector('img.s-image,img.s-product-image');
    if(!imgEl)return;
    const cb=bbox(card);if(!cb||cb.w<80||cb.h<80)return;
    // Salta se geometricamente sovrapposto a un s-search-result (stesso prodotto, altro wrapper)
    if(overlaps(cb))return;
    // Dedup per posizione (evita wrapper annidati tra belt products)
    const posKey=Math.round(cb.x/10)+'_'+Math.round(cb.y/10);
    if(seen.has(posKey))return;seen.add(posKey);

    const tEl=card.querySelector('h2 a span,h2 span,.a-size-base-plus,.a-size-medium');
    const title=tEl?tEl.innerText.trim():'';
    let stars=null;
    const sEl=card.querySelector('.a-icon-star-small .a-icon-alt,.a-icon-star .a-icon-alt');
    if(sEl){const m=sEl.innerText.match(/([\d,\.]+)/);if(m)stars=parseFloat(m[1].replace(',','.'))}
    let reviews=null;
    card.querySelectorAll('.a-size-base,.a-size-small').forEach(el=>{
      const t=el.innerText.replace(/[^\d]/g,'');
      if(t.length>1&&reviews===null){const n=parseInt(t);if(n>5)reviews=n;}
    });
    let price=null;
    const pEl=card.querySelector('.a-price .a-offscreen,.a-price-whole');
    if(pEl){const m=pEl.innerText.match(/([\d]+[,\.][\d]+)/);if(m)price=parseFloat(m[1].replace(',','.'))}
    const has_prime=!!card.querySelector('.a-icon-prime,[aria-label="Prime"]');
    const badges=[];
    card.querySelectorAll('.a-badge-label,.s-badge-text,.a-badge-text').forEach(el=>{
      const t=el.innerText.trim();if(t)badges.push(t);
    });
    out.push({
      type:'belt_product',asin,title,bbox:cb,
      stars,reviews,price,orig_price:null,discount_pct:null,
      has_prime,badges,img_url:imgEl.src,
      elements:{
        image: bbox(imgEl),
        price: bbox(card.querySelector('.a-price')),
        rating:bbox(card.querySelector('.a-icon-star-small,.a-icon-star')),
        title: bbox(tEl),
        badge:null,cta:null,
      }
    });
  });
  return out;
}
"""

JS_ACCEPT_COOKIES = """
() => {
  const fns=[
    ()=>{const e=document.querySelector('input[name="accept"]');if(e){e.click();return true;}},
    ()=>{const e=document.querySelector('#sp-cc-accept');if(e){e.click();return true;}},
    ()=>{for(const e of document.querySelectorAll('input[type="submit"]')){if(e.value&&e.value.toLowerCase().includes('accetta')){e.click();return true;}}},
    ()=>{for(const e of document.querySelectorAll('button')){if(e.innerText&&e.innerText.toLowerCase().includes('accetta')){e.click();return true;}}},
  ];
  for(const f of fns){try{if(f())return 'clicked';}catch(e){}}
  return 'not_found';
}
"""

# ── Scraper ───────────────────────────────────────────────────────────────────

def accept_cookies(page):
    time.sleep(2)
    r=page.evaluate(JS_ACCEPT_COOKIES); print("  Cookie:",r)
    if r=='clicked':
        try: page.wait_for_selector('#sp-cc,form[name="sp-cc"]',state='hidden',timeout=8000)
        except: pass
        time.sleep(2)

def scrape_page(page, url):
    print(f"\n-> Carico: {url}")
    try: page.goto(url,wait_until="domcontentloaded",timeout=30000)
    except PWTimeout: print("  Timeout")
    accept_cookies(page)
    try: page.wait_for_selector('[data-component-type="s-search-result"]',timeout=15000)
    except PWTimeout: print("  Nessun prodotto")
    time.sleep(2)
    page.evaluate("window.scrollTo(0,document.body.scrollHeight/3)"); time.sleep(1)
    page.evaluate("window.scrollTo(0,0)"); time.sleep(1)
    dims=page.evaluate("()=>({w:document.body.scrollWidth,h:document.body.scrollHeight})")
    ss=Image.open(BytesIO(page.screenshot(full_page=True)))
    prods=page.evaluate(JS_EXTRACT)
    belts=page.evaluate(JS_EXTRACT_BELTS)
    sbs=page.evaluate(JS_EXTRACT_SB)
    # Unisce i prodotti belt alla lista principale, ordinati per posizione Y
    all_prods=prods+belts
    all_prods.sort(key=lambda p:p["bbox"]["y"])
    print(f"  Prodotti griglia:{len(prods)} belt:{len(belts)} SB:{len(sbs)} screenshot:{ss.size}")
    for i,p in enumerate(all_prods[:3]):
        print(f"  prod[{i}] y={p['bbox']['y']:.0f} type={p['type']} title={p['title'][:35]}")
    if sbs:
        for sb in sbs:
            print(f"  SB: w={sb['bbox']['w']:.0f} y={sb['bbox']['y']:.0f} '{sb['headline'][:40]}'")
    print("  Analisi CV immagini...")
    analyze_all_images(all_prods)
    return {"url":url,"title":page.title(),"page_w":dims["w"],"page_h":dims["h"],
            "screenshot":ss,"products":all_prods,"sb_banners":sbs}

# ── Heatmap ───────────────────────────────────────────────────────────────────

def add_blob(c,cx,cy,sx,sy,strength):
    H,W=c.shape
    if cx<0 or cy<0 or cx>=W or cy>=H: return
    yy,xx=np.ogrid[:H,:W]
    c+=np.exp(-((xx-cx)**2/(2*sx**2)+(yy-cy)**2/(2*sy**2)))*strength

def build_heatmap(page_data, scores):
    W,H=page_data["screenshot"].size
    canvas=np.zeros((H,W),dtype=np.float32)

    # ── Prodotti (organici + sponsored in griglia) ──
    for prod,sc in zip(page_data["products"],scores):
        ctr=sc["total"]; el=prod.get("elements",{})
        for en,ew in ELEMENT_WEIGHTS.items():
            b=el.get(en)
            if not b: continue
            cx=int(b["x"]+b["w"]/2); cy=int(b["y"]+b["h"]/2)
            sx=max(int(b["w"]*0.40),6); sy=max(int(b["h"]*0.55),6)
            if en in("badge","price"):
                sx=max(int(b["w"]*0.35),5); sy=max(int(b["h"]*0.50),5)
            if en=="image" and prod.get("saliency_map") is not None:
                sal=prod["saliency_map"]; ss=sal.sum()
                if ss>0:
                    yg,xg=np.mgrid[0:200,0:200]
                    cx=int(b["x"]+(xg*sal).sum()/ss/200*b["w"])
                    cy=int(b["y"]+(yg*sal).sum()/ss/200*b["h"])
                    sx=max(int(b["w"]*0.25),5); sy=max(int(b["h"]*0.25),5)
            add_blob(canvas,cx,cy,sx,sy,ctr*ew)
        if not any(el.get(k) for k in ELEMENT_WEIGHTS):
            b=prod["bbox"]
            add_blob(canvas,int(b["x"]+b["w"]/2),int(b["y"]+b["h"]/3),
                     int(b["w"]*0.3),int(b["h"]*0.2),ctr)

    # ── Sponsored Brands carousel ──
    for sb in page_data.get("sb_banners",[]):
        b=sb["bbox"]
        base=0.95 if sb.get("is_top") else 0.70
        e=sb.get("elements",{})
        cx=int(b["x"]+b["w"]/2); cy=int(b["y"]+b["h"]/2)

        # SEMPRE: blob di sfondo garantito sull'intera area SB
        # Questo assicura che il banner sia sempre visibile nella heatmap
        # anche se i sub-elementi non vengono rilevati correttamente
        add_blob(canvas,cx,cy,int(b["w"]*0.38),int(b["h"]*0.55),base*0.90)

        # Sub-elementi se disponibili (aumentano la precisione locale)
        if e.get("logo"):
            lo=e["logo"]
            add_blob(canvas,int(lo["x"]+lo["w"]/2),int(lo["y"]+lo["h"]/2),
                     max(int(lo["w"]*0.55),14),max(int(lo["h"]*0.55),14),base*0.40)
        if e.get("headline"):
            hl=e["headline"]
            add_blob(canvas,int(hl["x"]+hl["w"]/2),int(hl["y"]+hl["h"]/2),
                     max(int(hl["w"]*0.45),12),max(int(hl["h"]*0.70),10),base*0.35)
        for idx,pi in enumerate((e.get("products") or [])[:5]):
            strength=base*0.55*math.exp(-idx*0.30)
            add_blob(canvas,int(pi["x"]+pi["w"]/2),int(pi["y"]+pi["h"]/2),
                     max(int(pi["w"]*0.50),14),max(int(pi["h"]*0.50),14),strength)

    if canvas.max()>0: canvas=(canvas-canvas.min())/(canvas.max()-canvas.min())
    canvas=gaussian_filter(canvas,sigma=6)
    if canvas.max()>0: canvas=(canvas-canvas.min())/(canvas.max()-canvas.min())

    # Forza heat floor sui banner SB: il banner è sempre visibile (arancio/giallo)
    # indipendentemente da quanti prodotti ci sono nella pagina
    for sb in page_data.get("sb_banners",[]):
        b=sb["bbox"]
        min_heat=0.72 if sb.get("is_top") else 0.52
        y1=max(0,int(b["y"])); y2=min(H,int(b["y"]+b["h"]))
        x1=max(0,int(b["x"])); x2=min(W,int(b["x"]+b["w"]))
        if y2>y1 and x2>x1:
            canvas[y1:y2,x1:x2]=np.maximum(canvas[y1:y2,x1:x2],min_heat)

    rgba=cm.jet(canvas); rgba[:,:,3]=np.clip(canvas*1.1,0,0.82)
    return Image.fromarray((rgba*255).astype(np.uint8),mode="RGBA")

# ── Report HTML ───────────────────────────────────────────────────────────────

def img_b64(img,quality=82):
    buf=BytesIO(); img.save(buf,format="JPEG",quality=quality)
    return base64.b64encode(buf.getvalue()).decode()

def img_b64_png(img):
    buf=BytesIO(); img.save(buf,format="PNG")
    return base64.b64encode(buf.getvalue()).decode()

def build_report(pages):
    sections=[]
    for i,page in enumerate(pages):
        prods,scores=page["products"],page["scores"]
        sbs=page.get("sb_banners",[])
        ranked_indices=sorted(range(len(prods)),key=lambda j:-scores[j]["total"])
        rank_by_idx={orig:rank+1 for rank,orig in enumerate(ranked_indices)}
        score_overlay=build_score_overlay(page,scores)

        def bar(v):
            return('<span style="display:inline-block;width:{:.0f}px;height:8px;'
                   'background:linear-gradient(90deg,#e87722,#f4c262);border-radius:2px;'
                   'vertical-align:middle"></span> <small>{:.2f}</small>').format(v*80,v)

        rows=[]
        for rank,orig_i in enumerate(ranked_indices[:10],1):
            p=prods[orig_i]; sc=scores[orig_i]; f=sc["factors"]
            vm=p.get("visual_metrics",{})
            rows.append("""
            <tr>
              <td style="text-align:center;color:#e87722;font-weight:bold">{rank}</td>
              <td style="font-size:12px;max-width:200px">{title}</td>
              <td>{stars}</td><td>{rev}</td><td>{price}</td>
              <td>{disc}</td><td style="font-size:11px">{badge}</td>
              <td>{prime}</td><td>{score}</td>
            </tr>
            <tr style="background:#1a1a1a;font-size:11px;color:#666">
              <td colspan="9" style="padding:3px 10px">
                pos {pos} · <span style="color:#fbbf24">kw {kw}</span> · stelle {rat} · rec {rv} · sconto {dis} ·
                prezzo {pr} · badge {bdg} · prime {prm} ·
                <span style="color:#4a9eff">visuale {vis}</span>
                <span style="color:#444"> nit:{nit} col:{col} life:{lif}</span>
              </td>
            </tr>""".format(
                rank=rank, title=(p.get("title") or "—")[:80],
                stars="{:.1f}★".format(p["stars"]) if p.get("stars") else "—",
                rev="{:,}".format(p["reviews"]) if p.get("reviews") else "—",
                price="€{:.2f}".format(p["price"]) if p.get("price") else "—",
                disc="-{}%".format(p["discount_pct"]) if p.get("discount_pct") else "—",
                badge=(", ".join(p.get("badges",[]))[:40]) or "—",
                prime="✓" if p.get("has_prime") else "—",
                score=bar(sc["total"]),
                pos=bar(f["position"]),kw=bar(f["keyword"]),rat=bar(f["rating"]),
                rv=bar(f["reviews"]),dis=bar(f["discount"]),pr=bar(f["price_rel"]),
                bdg=bar(f["badge"]),prm=bar(f["prime"]),vis=bar(f["visual"]),
                nit=vm.get("sharpness","?"),col=vm.get("colorfulness","?"),
                lif=vm.get("lifestyle","?")
            ))

        sb_info=""
        if sbs:
            items="".join(
                '<li style="color:#ccc;font-size:12px">'
                '{} (y={:.0f}px, w={:.0f}px, {}) — score {}</li>'.format(
                    sb.get("headline","—"),sb["bbox"]["y"],sb["bbox"]["w"],
                    "TOP" if sb.get("is_top") else "scroll",
                    "0.95" if sb.get("is_top") else "0.65")
                for sb in sbs)
            sb_info=('<div style="margin:8px 0;padding:10px;background:#1a1a1a;border-radius:6px">'
                     '<strong style="color:#a855f7">Sponsored Brands rilevati: {}</strong>'
                     '<ul style="margin:4px 0 0 16px">{}</ul></div>').format(len(sbs),items)

        pid="p{}".format(i)
        sections.append("""
        <section>
          <h2 style="color:#e87722">{title}</h2>
          <a href="{url}" style="color:#666;font-size:12px">{url}</a>
          {sb_info}
          <div style="margin:16px 0;display:flex;align-items:center;gap:20px;flex-wrap:wrap">
            <label style="color:#ccc;font-size:13px">
              Heatmap:
              <input type="range" id="sl_{pid}" min="0" max="100" value="65"
                style="width:130px;accent-color:#e87722;vertical-align:middle"
                oninput="document.getElementById('sv_{pid}').textContent=this.value+'%';
                         document.getElementById('ht_{pid}').style.opacity=this.value/100">
              <span id="sv_{pid}">65%</span>
            </label>
            <label style="color:#ccc;font-size:13px">
              <input type="checkbox" id="cb_{pid}" checked
                onchange="document.getElementById('sc_{pid}').style.display=this.checked?'block':'none'"
                style="accent-color:#e87722;vertical-align:middle">
              Badge CTR
            </label>
            <div style="font-size:11px;color:#666">
              <span style="color:#22c55e">■</span> alto≥0.70 &nbsp;
              <span style="color:#e87722">■</span> medio≥0.55 &nbsp;
              <span style="color:#dc2626">■</span> basso &nbsp;
              <span style="color:#a855f7">■</span> Sponsored Brands
            </div>
          </div>
          <div style="position:relative;display:inline-block;max-width:100%">
            <img src="data:image/jpeg;base64,{ss}"
                 style="display:block;max-width:100%;border-radius:6px">
            <img id="ht_{pid}" src="data:image/jpeg;base64,{ht}"
                 style="position:absolute;top:0;left:0;width:100%;height:100%;
                        border-radius:6px;opacity:.65;pointer-events:none">
            <img id="sc_{pid}" src="data:image/png;base64,{sc}"
                 style="position:absolute;top:0;left:0;width:100%;height:100%;
                        border-radius:6px;pointer-events:none">
          </div>
          <h3 style="margin-top:24px;color:#ccc">Top 10 per CTR Score</h3>
          <table style="width:100%;border-collapse:collapse;font-size:13px">
            <thead><tr style="background:#2a2a2a;color:#aaa;text-align:left">
              <th style="padding:7px">#</th><th>Prodotto</th><th>Stelle</th>
              <th>Rec.</th><th>Prezzo</th><th>Sconto</th>
              <th>Badge</th><th>Prime</th><th>Score</th>
            </tr></thead>
            <tbody>{rows}</tbody>
          </table>
          <p style="font-size:11px;color:#555;margin-top:12px">
            CTR: Posizione 28% · <span style="color:#fbbf24">Keyword titolo 8%</span> · Stelle 13% · Recensioni 9% · Sconto 11% · Badge 10% · Visuale 11% · Prezzo 7% · Prime 3%
          </p>
        </section>
        <hr style="border-color:#2a2a2a;margin:36px 0">
        """.format(
            title=page["title"],url=page["url"],pid=pid,sb_info=sb_info,
            ss=img_b64(page["screenshot"]),
            ht=img_b64(page["heatmap"].convert("RGB")),
            sc=img_b64_png(score_overlay),
            rows="".join(rows)
        ))

    return """<!DOCTYPE html>
<html lang="it"><head><meta charset="UTF-8"><title>Amazon CTR Heatmap</title>
<style>
  *{{box-sizing:border-box}} body{{margin:0;background:#111;color:#eee;font-family:system-ui,sans-serif}}
  header{{background:#1a1a1a;border-bottom:1px solid #333;padding:14px 28px;
          display:flex;align-items:center;gap:16px;flex-wrap:wrap}}
  main{{max-width:1100px;margin:0 auto;padding:28px}}
  table td,table th{{padding:6px 8px;border-bottom:1px solid #222}}
  a{{color:#e87722;text-decoration:none}}
  .lg{{display:inline-block;width:110px;height:11px;vertical-align:middle;border-radius:3px;
    background:linear-gradient(to right,#00008b,#0000ff,#00ffff,#00ff00,#ffff00,#ff8000,#ff0000)}}
</style></head><body>
<header>
  <strong style="color:#e87722;font-size:18px">Amazon.it · CTR Heatmap</strong>
  <span style="font-size:12px;color:#777">Bassa <span class="lg"></span> Alta</span>
  <small style="margin-left:auto;color:#555">Generato il {date}</small>
</header>
<main>{sections}</main>
</body></html>""".format(date=time.strftime('%d/%m/%Y %H:%M'),sections="".join(sections))

# ── Main ──────────────────────────────────────────────────────────────────────

def main(urls):
    if not urls: print("Uso: python3 amazon_heatmap.py <URL>"); sys.exit(1)
    pages=[]
    with sync_playwright() as pw:
        browser=pw.chromium.launch(headless=True,
            args=["--no-sandbox","--disable-blink-features=AutomationControlled","--lang=it-IT"])
        ctx=browser.new_context(viewport={"width":1280,"height":900},locale="it-IT",
            user_agent="Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36")
        ctx.add_init_script("Object.defineProperty(navigator,'webdriver',{get:()=>undefined});")
        page=ctx.new_page()
        for url in urls: pages.append(scrape_page(page,url))
        browser.close()
    for data in pages:
        prods=data["products"]
        if not prods:
            data["scores"]=[]; data["heatmap"]=Image.new("RGBA",data["screenshot"].size,0); continue
        prices=[p["price"] for p in prods if p.get("price")]
        med=float(np.median(prices)) if prices else 0.0
        max_rev=max((p.get("reviews") or 0 for p in prods),default=0)
        xs=[p["bbox"]["x"] for p in prods]
        n_cols=max(len(set(round(x/100)*100 for x in xs)),1)
        keyword=extract_keyword(data["url"])
        print(f"  Keyword estratta: '{keyword}'")
        scores=[]
        for idx,p in enumerate(prods):
            col=min(round((p["bbox"]["x"]-min(xs))/(data["page_w"]/n_cols)),n_cols-1)
            scores.append(compute_ctr_score(p,max_rev,med,idx//n_cols,col,n_cols,keyword))
        data["keyword"]=keyword
        data["scores"]=scores
        data["heatmap"]=build_heatmap(data,scores)
    html=build_report(pages)
    out=Path("amazon_heatmap_report.html")
    out.write_text(html,encoding="utf-8")
    print("\nReport:",out.resolve())
    import webbrowser; webbrowser.open(str(out.resolve()))

if __name__=="__main__":
    main(sys.argv[1:])
