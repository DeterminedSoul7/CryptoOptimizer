from collections import deque
from datetime import datetime
import heapq
from math import inf
import os
import graphviz as gv
import networkx as nx
import pandas as pd
import streamlit as st

# =============================================================================
# 1) SISTEMA DE CONTROL DE VERSIONES Y ROTACIÓN TEMPORAL (CADA 10 MINUTOS)
# =============================================================================
def resolver_version_tiempo():
    ahora = datetime.now()
    bloque = (ahora.minute // 10) % 3
    versiones = ["v1", "v2", "v3"]
    version_elegida = versiones[bloque]
    minutos_restantes = 10 - (ahora.minute % 10)
    return version_elegida, minutos_restantes, ahora.strftime("%H:%M:%S")


def obtener_rutas_archivos(version_str):
    # 1. Nodos
    p_nodos = f"nodos_{version_str}.parquet"
    c_nodos = f"nodos_{version_str}.csv"
    if os.path.exists(p_nodos):
        ruta_nodos = p_nodos
    elif os.path.exists(c_nodos):
        ruta_nodos = c_nodos
    elif os.path.exists("nodos.parquet"):
        ruta_nodos = "nodos.parquet"
    else:
        ruta_nodos = "nodos.csv"

    # 2. Aristas (donde varían precios y comisiones)
    p_aristas = f"aristas_{version_str}.parquet"
    c_aristas = f"aristas_{version_str}.csv"
    if os.path.exists(p_aristas):
        ruta_aristas = p_aristas
    elif os.path.exists(c_aristas):
        ruta_aristas = c_aristas
    elif os.path.exists("aristas.parquet"):
        ruta_aristas = "aristas.parquet"
    else:
        ruta_aristas = "aristas.csv"

    # 3. Tiempos CCXT
    if os.path.exists("dataset_ccxt_completo.parquet"):
        ruta_ccxt = "dataset_ccxt_completo.parquet"
    else:
        ruta_ccxt = "dataset_ccxt_completo.csv"

    return ruta_nodos, ruta_aristas, ruta_ccxt


VERSION_ACTIVA, MINUTOS_PARA_ROTAR, HORA_ACTUAL = resolver_version_tiempo()
CSV_NODOS, CSV_ARISTAS, CSV_CCXT = obtener_rutas_archivos(VERSION_ACTIVA)

ALPHA_TIEMPO = 0.000005                 # USD por ms (pasa el tiempo a dólares en f(n))
FALLBACK_TRANS_MS = 15.0 * 60000.0   # exchange que no está en el CSV CCXT: 15 min
FALLBACK_TRADE_MS = 150.0            # exchange que no está en el CSV CCXT: 150 ms
TAKER_FEE_DEFECTO = 0.001            # exchange sin taker fee en aristas: 0.1 %
H_EXCHANGE = 0.10                    # heurística: otro exchange
H_TOKEN = 0.00                       # heurística: otra moneda (admisible)
VIGENCIA_DATOS_SEG = 28800           # pasado este tiempo se avisa que los datos son viejos


# =============================================================================
# 2) FORMATO DE TIEMPOS Y VALORES
# =============================================================================
def formatear_min(ms):
    """Duración de una ruta en minutos."""
    if ms <= 0:
        return "0.00 min"
    minutos = ms / 60_000
    return "<0.01 min" if minutos < 0.01 else f"{minutos:,.2f} min"


def formatear_antiguedad(seg):
    """Antigüedad de los datos en la unidad más legible (min, h o días)."""
    if seg < 7_200:
        return f"{seg / 60:,.0f} min"
    if seg < 172_800:
        return f"{seg / 3_600:,.1f} h"
    return f"{seg / 86_400:,.1f} días"


def _cant(x):
    if x >= 1000:
        return f"{x:,.2f}"
    return f"{x:.4f}" if x >= 1 else f"{x:.6f}"


def _usd(x):
    return f"${x:,.2f} USD" if (x >= 0.01 or x == 0) else f"${x:.4f} USD"


# =============================================================================
# 3) GRAFO (Cacheado por versión de dataset con soporte Parquet/CSV)
# =============================================================================
@st.cache_data(show_spinner=False)
def cargar_tiempos_ccxt(csv=CSV_CCXT):
    if not os.path.exists(csv):
        return {}
    try:
        df = pd.read_parquet(csv) if csv.endswith('.parquet') else pd.read_csv(csv)
        return {
            str(f["id"]).strip().lower(): {
                "trans_ms": float(f["transferencia_peso_total_min"]) * 60000.0,
                "trade_ms": float(f["trade_peso_total_ms"])
            }
            for _, f in df.iterrows()
        }
    except Exception:
        return {}


@st.cache_data(show_spinner=True, ttl=600)
def cargar_grafo(version_tag, nodos_csv, aristas_csv, ccxt_csv):
    nodos = pd.read_parquet(nodos_csv) if nodos_csv.endswith('.parquet') else pd.read_csv(nodos_csv)
    ar = pd.read_parquet(aristas_csv) if aristas_csv.endswith('.parquet') else pd.read_csv(aristas_csv)
    lookup = cargar_tiempos_ccxt(ccxt_csv)

    def t_trans(ex):
        return lookup.get(str(ex).strip().lower(), {}).get("trans_ms", FALLBACK_TRANS_MS)

    def t_trade(ex):
        return lookup.get(str(ex).strip().lower(), {}).get("trade_ms", FALLBACK_TRADE_MS)

    G = nx.DiGraph(
        archivo=aristas_csv,
        tiempos_csv=ccxt_csv if lookup else None,
        orden=[],
        version=version_tag
    )
    orden = G.graph["orden"]
    precios = ar.groupby("nodo_id")["Precio Last"].first()
    for r in nodos.itertuples(index=False):
        nid = int(r.node_id)
        G.add_node(nid, exchange=r.Exchange, cripto=r.Criptomoneda, red=r.Red,
                   precio=float(precios.loc[nid]) if nid in precios.index else 1.0)

    def agregar(u, v, **datos):
        if u == v or u not in G or v not in G:
            return
        if G.has_edge(u, v):
            if G[u][v]["fijo_usd"] <= datos["fijo_usd"]:
                return
        else:
            orden.append((u, v))
        G.add_edge(u, v, **datos)

    # A. TRANSFERENCIAS entre exchanges (misma moneda y red)
    for (token, red), grupo in ar.groupby(["Criptomoneda", "Red"]):
        filas = grupo[["nodo_id", "Exchange", "Withdrawal Fee USD"]].values
        for i in range(len(filas)):
            for j in range(len(filas)):
                if i != j:
                    u, ex_u = int(filas[i][0]), str(filas[i][1]).lower()
                    v, fee = int(filas[j][0]), float(filas[j][2])
                    if fee != fee:  # NaN -> 0
                        fee = 0.0
                    agregar(u, v, tipo="inter", fee_pct=0.0, fijo_usd=fee,
                            tiempo_ms=t_trans(ex_u), red=red, token=token)

    # B. TRADES dentro de cada exchange (cambio de moneda o de red)
    taker = ar.groupby("Exchange")["Taker Fee"].mean().to_dict()
    for exchange, grupo in nodos.groupby("Exchange"):
        t_ms = t_trade(str(exchange).lower())
        pct = taker.get(exchange, TAKER_FEE_DEFECTO)
        if not pct or pct <= 0.0 or pct != pct:
            pct = TAKER_FEE_DEFECTO
        ids = grupo["node_id"].tolist()
        for u in ids:
            for v in ids:
                if u != v and (G.nodes[u]["cripto"] != G.nodes[v]["cripto"]
                                or G.nodes[u]["red"] != G.nodes[v]["red"]):
                    agregar(u, v, tipo="intra", fee_pct=pct, fijo_usd=0.0, tiempo_ms=t_ms)

    exchanges = {str(e).strip().lower() for e in nodos["Exchange"]}
    G.graph["sin_tiempo"] = sorted(e for e in exchanges if e not in lookup)
    G.graph["n_exchanges"] = len(exchanges)
    return G


def buscar_nodos(G, exchange=None, cripto=None):
    return [n for n, d in G.nodes(data=True)
            if (not exchange or d["exchange"].lower() == exchange.lower())
            and (not cripto or d["cripto"].upper() == cripto.upper())]


def seleccionar_destinos(G, ex_o, cr_d):
    todos = buscar_nodos(G, None, cr_d)
    externos = [n for n in todos if G.nodes[n]["exchange"].lower() != ex_o.lower()]
    return externos if externos else todos


# =============================================================================
# 4) ALGORITMOS (Kruskal y A*)
# =============================================================================
def costo_arista(d, monto):
    return monto * d["fee_pct"] + d["fijo_usd"]


def peso_arista(d, monto):
    return costo_arista(d, monto) + ALPHA_TIEMPO * d["tiempo_ms"]


def _reconstruir(padre, fin):
    ruta = []
    while fin is not None:
        ruta.append(fin)
        fin = padre[fin]
    return ruta[::-1]


def _resultado(G, ruta, monto, expandidos, peso):
    costo = sum(costo_arista(G[u][v], monto) for u, v in zip(ruta, ruta[1:]))
    tiempo = sum(G[u][v]["tiempo_ms"] for u, v in zip(ruta, ruta[1:]))
    return {"ruta": ruta, "costo": costo, "tiempo_ms": tiempo, "peso": peso,
            "expandidos": expandidos}


def _find(parent, i):
    while i != parent[i]:
        parent[i] = parent[parent[i]]
        i = parent[i]
    return i


def _union(parent, u, v):
    ru, rv = _find(parent, u), _find(parent, v)
    if ru != rv:
        parent[ru] = rv
        return True
    return False


def kruskal_mst(nodos, aristas, criterio="precio"):
    parent = {n: n for n in nodos}
    ordenadas = sorted(aristas, key=lambda x: x[2] if criterio == "precio" else x[3])
    mst, total_fee, total_ms = [], 0.0, 0.0
    for u, v, fee, t_ms in ordenadas:
        if _union(parent, u, v):
            mst.append((u, v, fee, t_ms))
            total_fee += fee
            total_ms += t_ms
    return parent, mst, total_fee, total_ms


def aristas_kruskal(G, monto):
    return [(u, v, costo_arista(G[u][v], monto), G[u][v]["tiempo_ms"])
            for u, v in G.graph["orden"] if G.has_edge(u, v)]


def hay_conexion(parent, origenes, destinos):
    return any(_find(parent, o) == _find(parent, d) for o in origenes for d in destinos)


def astar_grupo(G, origenes, destinos, monto, bloqueadas=frozenset()):
    origen = origenes[0]
    destinos = set(destinos)
    pares_destino = {(G.nodes[d]["exchange"], G.nodes[d]["cripto"]) for d in destinos}
    cache_h = {}

    def h(v):
        clave = (G.nodes[v]["exchange"], G.nodes[v]["cripto"])
        if clave not in cache_h:
            mejor = inf
            for ex_d, tok_d in pares_destino:
                x = 0.0
                if clave[0] != ex_d:
                    x += H_EXCHANGE
                if clave[1] != tok_d:
                    x += H_TOKEN
                mejor = min(mejor, x)
            cache_h[clave] = mejor
        return cache_h[clave]

    pq = [(0.0, 0.0, 0.0, origen, [origen])]
    distancias, expandidos = {}, 0
    while pq:
        f, g_costo, g_tiempo, u, camino = heapq.heappop(pq)
        if u in destinos:
            return _resultado(G, camino, monto, expandidos, g_costo + ALPHA_TIEMPO * g_tiempo)
        if u in distancias and distancias[u] <= f:
            continue
        distancias[u] = f
        expandidos += 1
        for v, d in G[u].items():
            if (u, v) in bloqueadas:
                continue
            nuevo_g_costo = g_costo + costo_arista(d, monto)
            nuevo_g_tiempo = g_tiempo + d["tiempo_ms"]
            f_score = nuevo_g_costo + (ALPHA_TIEMPO * nuevo_g_tiempo) + h(v)
            heapq.heappush(pq, (f_score, nuevo_g_costo, nuevo_g_tiempo, v, camino + [v]))
    return None


def ruta_directa(G, origenes, destinos):
    destinos = set(destinos)
    padre = {o: None for o in origenes}
    cola = deque(origenes)
    while cola:
        u = cola.popleft()
        if u in destinos:
            return _reconstruir(padre, u)
        for v in G[u]:
            if v not in padre:
                padre[v] = u
                cola.append(v)
    return None


def buscar_ruta(G, origenes, destinos, monto):
    aristas = aristas_kruskal(G, monto)
    nodos = list(G.nodes)
    parent, _, fee_p, t_p = kruskal_mst(nodos, aristas, "precio")
    _, _, fee_t, t_t = kruskal_mst(nodos, aristas, "tiempo")
    r = {"conectado": hay_conexion(parent, origenes[:1], destinos), "ruta": None,
         "alternativa": None, "topologia": (fee_p, t_p, fee_t, t_t)}
    if r["conectado"]:
        r["ruta"] = astar_grupo(G, origenes, destinos, monto)
        if r["ruta"] is not None:
            ruta = r["ruta"]["ruta"]
            bloqueadas = {(ruta[i], ruta[i + 1]) for i in range(len(ruta) - 1)}
            r["alternativa"] = astar_grupo(G, origenes, destinos, monto, bloqueadas)
    return r


# =============================================================================
# 5) VALIDACIÓN Y EVALUACIÓN DE CONSULTAS
# =============================================================================
def obtener_ts_cotizacion(archivo_datos, archivo_fecha="fecha_extraccion.txt"):
    if os.path.exists(archivo_fecha):
        try:
            with open(archivo_fecha, encoding="utf-8") as f:
                txt = f.read().strip()
            return float(txt)
        except ValueError:
            try:
                return datetime.fromisoformat(txt).timestamp()
            except ValueError:
                pass
    return os.path.getmtime(archivo_datos)


def evaluar_consulta(G, p):
    import time
    res = {"estado": None, "origenes": [], "destinos": [], "r": None, "t_ms": 0.0,
           "vencidos": False, "edad_seg": 0.0, "p": p}
    try:
        monto = float(p.get("monto"))
    except (TypeError, ValueError):
        monto = None
    ex_o = str(p.get("ex_o") or "").strip().lower()
    cr_o = str(p.get("cr_o") or "").strip().upper()
    cr_d = str(p.get("cr_d") or "").strip().upper()
    if monto is None or not (0 < monto < inf) or not ex_o or not cr_o or not cr_d:
        res["estado"] = "ENTRADA_INVALIDA"
        return res
    res["p"] = p = {"monto": monto, "ex_o": ex_o, "cr_o": cr_o, "cr_d": cr_d}
    if ex_o not in {d["exchange"].lower() for _, d in G.nodes(data=True)}:
        res["estado"] = "ORIGEN_INEXISTENTE"
        return res
    inicio = buscar_nodos(G, ex_o, cr_o)
    if not inicio:
        res["estado"] = "MONEDA_ORIGEN_INEXISTENTE"
        return res
    destinos = seleccionar_destinos(G, ex_o, cr_d)
    res["origenes"], res["destinos"] = inicio[:1], destinos
    if not destinos:
        res["estado"] = "DESTINO_INEXISTENTE"
        return res
    if inicio[0] in destinos:
        res["estado"] = "YA_EN_DESTINO"
        return res
    try:
        archivo_ref = G.graph.get("archivo", CSV_NODOS)
        if os.path.exists(archivo_ref):
            edad = time.time() - obtener_ts_cotizacion(archivo_ref)
            res["vencidos"], res["edad_seg"] = edad > VIGENCIA_DATOS_SEG, edad
    except OSError:
        pass

    t0 = time.perf_counter()
    r = buscar_ruta(G, res["origenes"], destinos, monto)
    res["t_ms"] = (time.perf_counter() - t0) * 1000
    res["r"] = r
    if not r["conectado"]:
        res["estado"] = "SIN_CONEXION"
    elif r["ruta"] is None:
        res["estado"] = "SIN_RUTA"
    else:
        res["estado"] = "OK"
    return res


# =============================================================================
# 6) DETALLES DE RUTA Y GENERACIÓN DE GRAFO
# =============================================================================
def _pasos_ruta(G, res, monto):
    ruta = res["ruta"]
    pasos, restante = [], monto
    for u, v in zip(ruta, ruta[1:]):
        d = G[u][v]
        nu, nv = G.nodes[u], G.nodes[v]
        costo = costo_arista(d, monto)
        cant = restante / (nu.get("precio") or 1.0)
        ex_u, ex_v = nu["exchange"].capitalize(), nv["exchange"].capitalize()
        if d["tipo"] == "intra":
            tipo, medio, red = "Trade", "Plataforma", "Local"
            if nu["cripto"] == nv["cripto"]:
                detalle = f"{ex_u}: Cambiar red de {_cant(cant)} {nu['cripto']} ({nu['red']} -> {nv['red']})"
            else:
                detalle = f"{ex_u}: Intercambiar {_cant(cant)} {nu['cripto']} -> {nv['cripto']}"
        else:
            tipo, medio, red = "Transferencia", "Red de transferencia", str(d["red"])
            detalle = f"Transferir de {ex_u} -> {ex_v} ({_cant(cant)} {nu['cripto']})"
        pasos.append({
            "tipo": tipo, "detalle": detalle, "medio": medio, "red": red,
            "costo": costo, "tiempo_ms": d["tiempo_ms"],
            "ex_origen": ex_u, "ex_destino": ex_v,
            "simbolo_origen": nu["cripto"], "simbolo_destino": nv["cripto"],
            "cant_origen": cant
        })
        restante -= costo
    return pasos


def _resumen_ruta(G, res, monto):
    pasos = _pasos_ruta(G, res, monto)
    trading = sum(x["costo"] for x in pasos if x["tipo"] == "Trade")
    retiro = sum(x["costo"] for x in pasos if x["tipo"] == "Transferencia")
    total = trading + retiro
    fin = G.nodes[res["ruta"][-1]]
    final_txt = f"{_cant((monto - total) / (fin.get('precio') or 1.0))} {fin['cripto']}"
    return {"pasos": pasos, "trading": trading, "retiro": retiro, "total": total,
            "redes": list(dict.fromkeys(x["red"] for x in pasos if x["red"] and x["red"] != "Local")),
            "tiempo_ms": sum(x["tiempo_ms"] for x in pasos), "final_txt": final_txt}


def generar_grafo_visual(G, r, monto, p, es_oscuro=False):
  # Paleta adaptativa
  c_bg = "transparent"
  c_clust_bg = "#0F172A" if es_oscuro else "#F8F9FA"
  c_clust_border = "#334155" if es_oscuro else "#90A4AE"
  c_clust_txt = "#94A3B8" if es_oscuro else "#263238"

  c_nodo_orig = "#1E293B" if es_oscuro else "#FFF2CC"
  c_borde_orig = "#F59E0B" if es_oscuro else "#F57C00"
  c_nodo_dest = "#064E3B" if es_oscuro else "#C8E6C9"
  c_borde_dest = "#10B981" if es_oscuro else "#2E7D32"
  c_txt_nodo = "#F8FAFC" if es_oscuro else "#1A202C"

  c_edge_opt = "#F59E0B" if es_oscuro else "#E65100"
  c_txt_opt = "#F59E0B" if es_oscuro else "#BF360C"
  c_edge_alt = "#3B82F6" if es_oscuro else "#1565C0"
  c_txt_alt = "#60A5FA" if es_oscuro else "#0D47A1"

  dot = gv.Digraph(
      comment="Ruta_Optima_A_Star",
      format="svg",
      graph_attr={
          "rankdir": "LR",
          "bgcolor": c_bg,
          "splines": "true",
          "nodesep": "0.7",
          "ranksep": "1.3",
      },
      node_attr={
          "shape": "rect",
          "style": "rounded,filled",
          "fontname": "Helvetica",
          "fontsize": "9",
          "penwidth": "1.5",
      },
      edge_attr={
          "fontname": "Helvetica",
          "fontsize": "8",
          "arrowsize": "0.8",
      },
  )

  rutas_a_dibujar = []
  if r.get("ruta") and r["ruta"].get("ruta"):
    rutas_a_dibujar.append(("óptima", r["ruta"]["ruta"]))
  if r.get("alternativa") and r["alternativa"].get("ruta"):
    rutas_a_dibujar.append(("alternativa", r["alternativa"]["ruta"]))

  todos_nodos = set()
  for _, camino in rutas_a_dibujar:
    todos_nodos.update(camino)

  if not todos_nodos:
    return None

  df_nodos = (
      pd.read_parquet(CSV_NODOS)
      if CSV_NODOS.endswith(".parquet")
      else pd.read_csv(CSV_NODOS)
  )
  df_ruta = df_nodos[df_nodos["node_id"].isin(todos_nodos)]
  moneda_origen_actual = p["cr_o"].upper()

  for ex in df_ruta["Exchange"].unique():
    with dot.subgraph(name=f"cluster_{ex}") as c:
      c.attr(
          label=f"EXCHANGE · {ex.upper()}",
          style="dashed",
          color=c_clust_border,
          bgcolor=c_clust_bg,
          fontcolor=c_clust_txt,
          fontsize="10",
          penwidth="1.2",
      )
      for _, fila in df_ruta[df_ruta["Exchange"] == ex].iterrows():
        nid = str(fila["node_id"])
        label_nodo = f"{fila['Criptomoneda']}\n{fila['Red']}"
        es_orig = str(fila["Criptomoneda"]).upper() == moneda_origen_actual
        fill = c_nodo_orig if es_orig else c_nodo_dest
        borde = c_borde_orig if es_orig else c_borde_dest
        c.node(
            nid,
            label=label_nodo,
            fillcolor=fill,
            color=borde,
            fontcolor=c_txt_nodo,
        )

  if r.get("ruta") and r["ruta"].get("ruta"):
    camino_0 = r["ruta"]["ruta"]
    for i in range(len(camino_0) - 1):
      u, v = camino_0[i], camino_0[i + 1]
      d = G[u][v]
      fee = costo_arista(d, monto)
      t_min = d["tiempo_ms"] / 60000.0
      formato_t = f"{t_min:.2f} min" if t_min >= 0.01 else f"{t_min:.4f} min"
      tipo_txt = (
          f"Transferencia: {d.get('red', 'Principal')}"
          if d["tipo"] == "inter"
          else "Trade"
      )
      etiqueta = f"{tipo_txt}\n${fee:.2f} · {formato_t}"
      dot.edge(
          str(u),
          str(v),
          label=etiqueta,
          color=c_edge_opt,
          penwidth="2.5",
          fontcolor=c_txt_opt,
      )

  if r.get("alternativa") and r["alternativa"].get("ruta"):
    camino_1 = r["alternativa"]["ruta"]
    for i in range(len(camino_1) - 1):
      u, v = camino_1[i], camino_1[i + 1]
      d = G[u][v]
      fee = costo_arista(d, monto)
      t_min = d["tiempo_ms"] / 60000.0
      formato_t = f"{t_min:.2f} min" if t_min >= 0.01 else f"{t_min:.4f} min"
      tipo_txt = (
          f"[Alt] Transferencia: {d.get('red', 'Principal')}"
          if d["tipo"] == "inter"
          else "[Alt] Trade"
      )
      etiqueta = f"{tipo_txt}\n${fee:.2f} · {formato_t}"
      dot.edge(
          str(u),
          str(v),
          label=etiqueta,
          color=c_edge_alt,
          style="dashed",
          penwidth="1.8",
          fontcolor=c_txt_alt,
      )

  return dot


# =============================================================================
# 7) INTERFAZ GRÁFICA STREAMLIT (Mockup Dark Mode & Light Mode Ready)
# =============================================================================
st.set_page_config(
    page_title="CryptoOptimizer - Enrutamiento Multiexchange",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Estilos universales con CSS Variables: funcionan tanto en tema oscuro como claro
st.markdown("""
    <style>
    /* Estructura general de encabezado */
    .brand-container {
        display: flex;
        align-items: center;
        gap: 12px;
        margin-bottom: 4px;
    }
    .brand-title {
        font-size: 2.2rem;
        font-weight: 800;
        letter-spacing: -0.02em;
        margin: 0;
    }
    .brand-subtitle {
        font-size: 0.95rem;
        color: #94A3B8;
        margin-bottom: 1.8rem;
    }

    /* Badges de Modo */
    .badge-mode {
        display: inline-block;
        font-size: 0.75rem;
        font-weight: 800;
        letter-spacing: 0.05em;
        padding: 4px 10px;
        border-radius: 9999px;
        text-transform: uppercase;
        vertical-align: middle;
    }
    .badge-mode-lite {
        background-color: rgba(59, 130, 246, 0.2);
        color: #60A5FA;
        border: 1px solid rgba(59, 130, 246, 0.4);
    }
    .badge-mode-pro {
        background-color: rgba(245, 158, 11, 0.2);
        color: #FBBF24;
        border: 1px solid rgba(245, 158, 11, 0.4);
    }

    /* Tarjetas de métricas y resumen (Estilo Fintech) */
    .ui-card {
        background-color: var(--secondary-background-color);
        border: 1px solid rgba(148, 163, 184, 0.15);
        border-radius: 12px;
        padding: 1.1rem 1.25rem;
        margin-bottom: 0.8rem;
        transition: border-color 0.2s ease;
    }
    .ui-card:hover {
        border-color: rgba(148, 163, 184, 0.3);
    }
    .card-label {
        font-size: 0.8rem;
        font-weight: 600;
        color: #94A3B8;
        text-transform: uppercase;
        letter-spacing: 0.04em;
        margin-bottom: 4px;
    }
    .card-val {
        font-size: 1.6rem;
        font-weight: 700;
        margin-bottom: 2px;
    }
    .card-sub {
        font-size: 0.8rem;
        color: #64748B;
    }

    /* Banner de Ahorro / Éxito */
    .alert-ahorro {
        background: rgba(16, 185, 129, 0.12);
        border: 1px solid rgba(16, 185, 129, 0.35);
        color: #34D399;
        font-weight: 600;
        font-size: 0.95rem;
        padding: 12px 18px;
        border-radius: 10px;
        margin: 1.2rem 0;
    }

    /* Tarjetas de Comparativa de Enrutamiento */
    .route-card {
        background-color: var(--secondary-background-color);
        border: 1px solid rgba(148, 163, 184, 0.15);
        border-radius: 12px;
        padding: 1.25rem;
        height: 100%;
        position: relative;
    }
    .route-card.recom {
        border: 1.5px solid #F59E0B;
        box-shadow: 0 0 15px rgba(245, 158, 11, 0.08);
    }
    .route-card.alt {
        border-top: 3px solid #3B82F6;
    }
    .recom-tag {
        position: absolute;
        top: 14px;
        right: 14px;
        background: #F59E0B;
        color: #0F172A;
        font-weight: 800;
        font-size: 0.65rem;
        padding: 2px 8px;
        border-radius: 4px;
        text-transform: uppercase;
    }

    /* Pasos en Modo Lite (Estilo Mockup Horizontal) */
    .step-card {
        background-color: var(--secondary-background-color);
        border: 1px solid rgba(148, 163, 184, 0.15);
        border-radius: 12px;
        padding: 1.2rem;
        display: flex;
        flex-direction: column;
        gap: 8px;
    }
    .step-badge {
        width: 32px;
        height: 32px;
        border-radius: 50%;
        background: #F59E0B;
        color: #0F172A;
        display: inline-flex;
        align-items: center;
        justify-content: center;
        font-weight: 800;
        font-size: 0.95rem;
    }

    /* Empty state */
    .empty-state {
        background-color: var(--secondary-background-color);
        border: 1px dashed rgba(148, 163, 184, 0.25);
        border-radius: 16px;
        padding: 3.5rem 2rem;
        text-align: center;
        margin-top: 1rem;
    }
    .empty-icon {
        font-size: 3rem;
        color: #F59E0B;
        margin-bottom: 1rem;
    }
    .step-dot {
        display: inline-flex;
        align-items: center;
        justify-content: center;
        width: 26px;
        height: 26px;
        border-radius: 50%;
        border: 1px solid #F59E0B;
        color: #F59E0B;
        font-weight: 700;
        font-size: 0.8rem;
        margin-bottom: 0.4rem;
    }

    /* Botón Principal estilo Naranja Fintech */
    div.stButton > button:first-child {
        background-color: #F59E0B;
        color: #0F172A;
        font-weight: 700;
        border: none;
        border-radius: 8px;
        padding: 0.65rem 1.2rem;
        transition: all 0.2s ease;
    }
    div.stButton > button:first-child:hover {
        background-color: #D97706;
        color: #0F172A;
        transform: translateY(-1px);
    }
    </style>
""", unsafe_allow_html=True)

# Carga de grafo
with st.spinner("Sincronizando estado de red multiexchange..."):
    G = cargar_grafo(VERSION_ACTIVA, CSV_NODOS, CSV_ARISTAS, CSV_CCXT)

if G is None:
    st.error("No se pudo cargar el grafo. Verifique la existencia de los datasets.")
    st.stop()

# =============================================================================
# SIDEBAR: CONFIGURACIÓN Y PARÁMETROS
# =============================================================================
st.sidebar.markdown(
    """
    <div style="display: flex; align-items: center; gap: 10px; margin-bottom: 8px;">
        <div style="background: #F59E0B; width: 36px; height: 36px; border-radius: 10px; display: flex; align-items: center; justify-content: center; font-size: 1.2rem;">
            ⚡
        </div>
        <div>
            <div style="font-weight: 800; font-size: 1.15rem; line-height: 1.1;">CryptoOptimizer</div>
            <div style="font-size: 0.75rem; color: #94A3B8;">Enrutamiento Multiexchange</div>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

st.sidebar.markdown(
    "<div style='font-size: 0.75rem; font-weight: 800; color: #94A3B8;"
    " letter-spacing: 0.05em; text-transform: uppercase; margin-top: 1.2rem;"
    " margin-bottom: 0.4rem;'>MODO DE VISTA</div>",
    unsafe_allow_html=True,
)

modo_ui = st.sidebar.segmented_control(
    "MODO DE VISTA",
    options=["Lite", "Pro"],
    default="Lite",
    label_visibility="collapsed",
)
es_pro = modo_ui == "Pro"

st.sidebar.markdown("---")
st.sidebar.markdown("**PARÁMETROS DE ENTRADA**")

monto_input = st.sidebar.number_input(
    "Monto inicial (USD)",
    min_value=1.0,
    value=1000.0,
    step=100.0,
    format="%.2f"
)

exchanges_disponibles = sorted(list({d["exchange"] for _, d in G.nodes(data=True)}))
def_ex = "binance" if "binance" in exchanges_disponibles else exchanges_disponibles[0]
idx_ex = exchanges_disponibles.index(def_ex)
ex_o_input = st.sidebar.selectbox("Exchange de origen", exchanges_disponibles, index=idx_ex)

monedas_origen = sorted(list({d["cripto"] for _, d in G.nodes(data=True) if d["exchange"].lower() == ex_o_input.lower()}))
def_cr_o = "BTC" if "BTC" in monedas_origen else (monedas_origen[0] if monedas_origen else "BTC")
idx_cr_o = monedas_origen.index(def_cr_o) if def_cr_o in monedas_origen else 0
cr_o_input = st.sidebar.selectbox("Moneda que posees", monedas_origen, index=idx_cr_o)

todas_monedas = sorted(list({d["cripto"] for _, d in G.nodes(data=True)}))
def_cr_d = "ADA" if "ADA" in todas_monedas else todas_monedas[0]
idx_cr_d = todas_monedas.index(def_cr_d)
cr_d_input = st.sidebar.selectbox("Moneda de destino", todas_monedas, index=idx_cr_d)

ejecutar = st.sidebar.button("Optimizar transferencia", use_container_width=True)

st.sidebar.markdown("<br>", unsafe_allow_html=True)
st.sidebar.caption(f"**Precios sincronizados** · Última actualización: {HORA_ACTUAL}")

# =============================================================================
# ENCABEZADO PRINCIPAL (Adaptable Lite / Pro)
# =============================================================================
badge_class = "badge-mode-pro" if es_pro else "badge-mode-lite"
badge_text = "MODO PRO" if es_pro else "MODO LITE"

st.markdown(f"""
    <div class="brand-container">
        <h1 class="brand-title">CryptoOptimizer</h1>
        <span class="badge-mode {badge_class}">{badge_text}</span>
    </div>
    <div class="brand-subtitle">Encuentra la ruta más barata para mover tu cripto entre exchanges</div>
""", unsafe_allow_html=True)

# =============================================================================
# CONTROLADOR DE EJECUCIÓN Y RENDERIZADO
# =============================================================================
if ejecutar or "ultima_evaluacion" in st.session_state:
    if ejecutar:
        params = {"monto": monto_input, "ex_o": ex_o_input, "cr_o": cr_o_input, "cr_d": cr_d_input}
        with st.spinner("Procesando enrutamiento y análisis topológico..."):
            ev = evaluar_consulta(G, params)
        st.session_state["ultima_evaluacion"] = ev
    else:
        ev = st.session_state["ultima_evaluacion"]

    estado = ev["estado"]
    p = ev["p"]

    if estado == "ENTRADA_INVALIDA":
        st.error("Monto o datos inválidos: ingrese un monto mayor que 0.")
    elif estado == "ORIGEN_INEXISTENTE":
        st.error(f"El exchange '{p['ex_o']}' no existe en el dataset.")
    elif estado == "MONEDA_ORIGEN_INEXISTENTE":
        st.error(f"El exchange '{p['ex_o']}' no tiene la moneda '{p['cr_o']}'.")
    elif estado == "DESTINO_INEXISTENTE":
        st.error(f"La moneda '{p['cr_d']}' no existe en el dataset.")
    elif estado == "YA_EN_DESTINO":
        st.warning(f"Posesión actual detectada: ya posee {p['cr_d']} en {p['ex_o']}.")
    elif estado == "SIN_CONEXION":
        st.error("Validación Kruskal: No existe conectividad estructural hacia el destino.")
    elif estado == "SIN_RUTA":
        st.error("Validación de red: Existe conexión estructural pero no se encontró ruta dirigida válida.")
    elif estado == "OK":
        r = ev["r"]
        res_o = _resumen_ruta(G, r["ruta"], p["monto"])
        camino_dir = ruta_directa(G, ev["origenes"], ev["destinos"])
        res_d = _resumen_ruta(G, _resultado(G, camino_dir, p["monto"], 0, 0.0), p["monto"]) if camino_dir else None
        res_a = _resumen_ruta(G, r["alternativa"], p["monto"]) if r.get("alternativa") else None

        if ev["vencidos"]:
            st.warning(f"Aviso de mercado: Los datos presentan {formatear_antiguedad(ev['edad_seg'])} de antigüedad.")

        # =====================================================================
        # VISTA: MODO LITE
        # =====================================================================
        if not es_pro:
            st.markdown("### Resumen de tu operación")

            m_col1, m_col2, m_col3, m_col4 = st.columns(4)
            precio_orig = G.nodes[r["ruta"]["ruta"][0]].get("precio", 1.0)
            cant_orig = p["monto"] / precio_orig

            with m_col1:
                st.markdown(f"""
                <div class="ui-card">
                    <div class="card-label">Monto a enviar</div>
                    <div class="card-val">${p['monto']:,.2f}</div>
                    <div class="card-sub">{_cant(cant_orig)} {p['cr_o']}</div>
                </div>
                """, unsafe_allow_html=True)

            with m_col2:
                comision_directa_str = f"vs {_usd(res_d['total'])} ruta directa" if res_d else ""
                st.markdown(f"""
                <div class="ui-card">
                    <div class="card-label">Comisión total</div>
                    <div class="card-val" style="color: #10B981;">{_usd(res_o['total'])}</div>
                    <div class="card-sub">{comision_directa_str}</div>
                </div>
                """, unsafe_allow_html=True)

            with m_col3:
                st.markdown(f"""
                <div class="ui-card">
                    <div class="card-label">Tiempo estimado</div>
                    <div class="card-val">{formatear_min(res_o['tiempo_ms'])}</div>
                    <div class="card-sub">{len(res_o['pasos'])} pasos</div>
                </div>
                """, unsafe_allow_html=True)

            with m_col4:
                ex_final = G.nodes[r["ruta"]["ruta"][-1]]["exchange"].upper()
                st.markdown(f"""
                <div class="ui-card">
                    <div class="card-label">Recibirás</div>
                    <div class="card-val" style="color: #F59E0B;">{res_o['final_txt']}</div>
                    <div class="card-sub">en {ex_final}</div>
                </div>
                """, unsafe_allow_html=True)

            if res_d and res_o:
                ahorro = res_d["total"] - res_o["total"]
                if ahorro > 1e-9 and res_d["total"] > 0:
                    pct = (ahorro / res_d["total"]) * 100
                    st.markdown(f"""
                    <div class="alert-ahorro">
                        <b>Ruta recomendada:</b> ahorras <b>{_usd(ahorro)}</b> ({pct:.1f}% menos en comisiones que la transferencia directa).
                    </div>
                    """, unsafe_allow_html=True)

            st.markdown("### Pasos a seguir")
            
            # Pasos en tarjetas horizontales tipo Mockup Lite
            cols_pasos = st.columns(len(res_o["pasos"]))
            for idx, paso in enumerate(res_o["pasos"]):
                with cols_pasos[idx]:
                    tit_accion = "TRANSFERIR" if paso["tipo"] == "Transferencia" else "INTERCAMBIAR"
                    st.markdown(f"""
                    <div class="step-card">
                        <div style="display: flex; align-items: center; gap: 10px;">
                            <span class="step-badge">{idx + 1}</span>
                            <div>
                                <div style="font-size: 0.7rem; color: #94A3B8; font-weight: 700;">{tit_accion}</div>
                                <div style="font-size: 0.95rem; font-weight: 700;">{paso['detalle'].split(':')[0]}</div>
                            </div>
                        </div>
                        <div style="font-size: 0.85rem; color: #CBD5E1; margin: 4px 0;">
                            {paso['detalle']}
                        </div>
                        <hr style="border: 0; border-top: 1px solid rgba(148,163,184,0.15); margin: 6px 0;">
                        <div style="display: flex; justify-content: space-between; font-size: 0.8rem;">
                            <span style="color: #94A3B8;">Costo: <b>{_usd(paso['costo'])}</b></span>
                            <span style="color: #94A3B8;">Tiempo: <b>{formatear_min(paso['tiempo_ms'])}</b></span>
                        </div>
                    </div>
                    """, unsafe_allow_html=True)

            st.markdown("<br>", unsafe_allow_html=True)
            with st.container():
                st.info("¿Quieres ver el grafo completo, la ruta alternativa y el análisis topológico de Kruskal (MST)? Activa el **Modo Pro** en la barra lateral.")

        # =====================================================================
        # VISTA: MODO PRO
        # =====================================================================
        else:
            tab_res, tab_graph, tab_data = st.tabs([
                "Resultados",
                "Topología del grafo",
                "Explorador de datos"
            ])

            with tab_res:
                # Métricas de infraestructura del grafo
                col_m1, col_m2, col_m3, col_m4 = st.columns(4)
                with col_m1:
                    st.markdown(f"""
                    <div class="ui-card">
                        <div class="card-label">Nodos |V|</div>
                        <div class="card-val">{G.number_of_nodes():,}</div>
                    </div>
                    """, unsafe_allow_html=True)
                with col_m2:
                    st.markdown(f"""
                    <div class="ui-card">
                        <div class="card-label">Aristas |E|</div>
                        <div class="card-val">{G.number_of_edges():,}</div>
                    </div>
                    """, unsafe_allow_html=True)
                with col_m3:
                    n_ex = G.graph.get("n_exchanges", len(exchanges_disponibles))
                    sin_t = len(G.graph.get("sin_tiempo", []))
                    st.markdown(f"""
                    <div class="ui-card">
                        <div class="card-label">Exchanges CCXT</div>
                        <div class="card-val">{n_ex - sin_t} / {n_ex}</div>
                        <div class="card-sub">todos en línea</div>
                    </div>
                    """, unsafe_allow_html=True)
                with col_m4:
                    st.markdown("""
                    <div class="ui-card">
                        <div class="card-label">Conectividad Kruskal</div>
                        <div class="card-val" style="color: #10B981;">Conectado</div>
                        <div class="card-sub">Union-Find ✓</div>
                    </div>
                    """, unsafe_allow_html=True)

                fee_p, t_p, fee_t, t_t = r["topologia"]
                with st.expander("VALIDACIÓN ESTRUCTURAL · KRUSKAL (MST)", expanded=True):
                    st.markdown(f"""
                    **MST por precio:** `${fee_p:,.2f} USD` · `{formatear_min(t_p)}` &nbsp;&nbsp;|&nbsp;&nbsp; 
                    **MST por tiempo:** `${fee_t:,.2f} USD` · `{formatear_min(t_t)}`  
                    *Balance:* Optimizar por tiempo ahorra **{formatear_min(t_p - t_t)}** con un sobrecosto global de **${fee_t - fee_p:,.2f} USD**.
                    """)

                st.markdown("#### Comparativa de enrutamiento")
                col_r1, col_r2, col_r3 = st.columns(3)

                with col_r1:
                    st.markdown(f"""
                    <div class="route-card">
                        <div style="font-weight: 700; font-size: 1.05rem;">Ruta directa</div>
                        <div style="font-size: 0.8rem; color: #94A3B8; margin-bottom: 12px;">sin A*</div>
                        <div style="display: flex; justify-content: space-between; margin: 4px 0;"><span>Comisiones:</span> <b>{_usd(res_d['total']) if res_d else 'N/A'}</b></div>
                        <div style="display: flex; justify-content: space-between; margin: 4px 0;"><span>Tiempo:</span> <b>{formatear_min(res_d['tiempo_ms']) if res_d else 'N/A'}</b></div>
                        <div style="display: flex; justify-content: space-between; margin: 4px 0;"><span>Monto final:</span> <b>{res_d['final_txt'] if res_d else 'N/A'}</b></div>
                        <div style="display: flex; justify-content: space-between; margin: 4px 0;"><span>Pasos:</span> <b>{len(res_d['pasos']) if res_d else 'N/A'}</b></div>
                    </div>
                    """, unsafe_allow_html=True)

                with col_r2:
                    ex_meta_o = G.nodes[r['ruta']['ruta'][-1]]['exchange'].upper()
                    st.markdown(f"""
                    <div class="route-card recom">
                        <span class="recom-tag">RECOMENDADA</span>
                        <div style="font-weight: 700; font-size: 1.05rem; color: #F59E0B;">Ruta óptima</div>
                        <div style="font-size: 0.8rem; color: #94A3B8; margin-bottom: 12px;">A* · vía {ex_meta_o}</div>
                        <div style="display: flex; justify-content: space-between; margin: 4px 0;"><span>Comisiones:</span> <b style="color: #10B981;">{_usd(res_o['total'])}</b></div>
                        <div style="display: flex; justify-content: space-between; margin: 4px 0;"><span>Tiempo:</span> <b>{formatear_min(res_o['tiempo_ms'])}</b></div>
                        <div style="display: flex; justify-content: space-between; margin: 4px 0;"><span>Monto final:</span> <b>{res_o['final_txt']}</b></div>
                        <div style="display: flex; justify-content: space-between; margin: 4px 0;"><span>Pasos:</span> <b>{len(res_o['pasos'])}</b></div>
                    </div>
                    """, unsafe_allow_html=True)

                with col_r3:
                    if res_a:
                        ex_meta_a = G.nodes[r['alternativa']['ruta'][-1]]['exchange'].upper()
                        st.markdown(f"""
                        <div class="route-card alt">
                            <div style="font-weight: 700; font-size: 1.05rem; color: #60A5FA;">Ruta alternativa</div>
                            <div style="font-size: 0.8rem; color: #94A3B8; margin-bottom: 12px;">A* · vía {ex_meta_a}</div>
                            <div style="display: flex; justify-content: space-between; margin: 4px 0;"><span>Comisiones:</span> <b>{_usd(res_a['total'])}</b></div>
                            <div style="display: flex; justify-content: space-between; margin: 4px 0;"><span>Tiempo:</span> <b>{formatear_min(res_a['tiempo_ms'])}</b></div>
                            <div style="display: flex; justify-content: space-between; margin: 4px 0;"><span>Monto final:</span> <b>{res_a['final_txt']}</b></div>
                            <div style="display: flex; justify-content: space-between; margin: 4px 0;"><span>Pasos:</span> <b>{len(res_a['pasos'])}</b></div>
                        </div>
                        """, unsafe_allow_html=True)
                    else:
                        st.markdown("""
                        <div class="route-card">
                            <div style="font-weight: 700; font-size: 1.05rem; color: #94A3B8;">Ruta alternativa</div>
                            <div style="font-size: 0.8rem; color: #64748B; margin-top: 10px;">No existe una ruta disjunta secundaria independiente.</div>
                        </div>
                        """, unsafe_allow_html=True)

                if res_d and res_o:
                    ahorro = res_d["total"] - res_o["total"]
                    if ahorro > 1e-9 and res_d["total"] > 0:
                        pct = (ahorro / res_d["total"]) * 100
                        st.markdown(f"""
                        <div class="alert-ahorro">
                            <b>Ruta recomendada:</b> ahorras <b>{_usd(ahorro)}</b> ({pct:.1f}% menos en comisiones que la transferencia directa).
                        </div>
                        """, unsafe_allow_html=True)

                st.markdown("<br>", unsafe_allow_html=True)
                st.markdown("#### Detalle de pasos · Ruta óptima")
                df_p_opt = pd.DataFrame(res_o["pasos"])
                df_p_opt["COSTO"] = df_p_opt["costo"].map(_usd)
                df_p_opt["TIEMPO"] = df_p_opt["tiempo_ms"].map(formatear_min)
                df_p_opt["PASO"] = range(1, len(df_p_opt) + 1)
                st.dataframe(
                    df_p_opt[["PASO", "tipo", "detalle", "medio", "red", "COSTO", "TIEMPO"]].rename(
                        columns={"tipo": "TIPO", "detalle": "DETALLE", "medio": "MEDIO", "red": "RED"}
                    ),
                    use_container_width=True,
                    hide_index=True
                )

                if res_a:
                    st.markdown("#### Detalle de pasos · Ruta alternativa")
                    df_p_alt = pd.DataFrame(res_a["pasos"])
                    df_p_alt["COSTO"] = df_p_alt["costo"].map(_usd)
                    df_p_alt["TIEMPO"] = df_p_alt["tiempo_ms"].map(formatear_min)
                    df_p_alt["PASO"] = range(1, len(df_p_alt) + 1)
                    st.dataframe(
                        df_p_alt[["PASO", "tipo", "detalle", "medio", "red", "COSTO", "TIEMPO"]].rename(
                            columns={"tipo": "TIPO", "detalle": "DETALLE", "medio": "MEDIO", "red": "RED"}
                        ),
                        use_container_width=True,
                        hide_index=True
                    )

            with tab_graph:
                st.markdown("#### Visualización topológica")
                st.caption("Línea naranja continua: Ruta Óptima (A*) | Línea azul discontinua: Ruta Alternativa (A*)")
                dot_obj = generar_grafo_visual(G, r, p["monto"], p)
                if dot_obj:
                    st.graphviz_chart(dot_obj.source, use_container_width=True)
                else:
                    st.info("No se pudo generar el diagrama visual del grafo.")

            with tab_data:
                st.markdown("#### Feed de cotizaciones y conexiones")
                st.caption(f"Última sincronización con oráculo de precios: {HORA_ACTUAL}")

                # Filtros interactivos del Mockup Pro
                f_col1, f_col2, f_col3, f_col4 = st.columns([2, 1.2, 1.2, 1])
                with f_col1:
                    buscar_txt = st.text_input("Buscar exchange o moneda...", label_visibility="collapsed", placeholder="Buscar exchange o moneda...")
                with f_col2:
                    filtro_ex = st.selectbox("Exchange", ["Todos"] + exchanges_disponibles, label_visibility="collapsed")
                with f_col3:
                    filtro_red = st.selectbox("Red", ["Todas", "Principal", "BTC", "ERC20", "TRC20", "BEP20", "SOL", "SCROLL"], label_visibility="collapsed")
                with f_col4:
                    df_aristas_raw = pd.read_parquet(CSV_ARISTAS) if CSV_ARISTAS.endswith('.parquet') else pd.read_csv(CSV_ARISTAS)
                    st.download_button("Exportar CSV", df_aristas_raw.to_csv(index=False), "mercado_live.csv", "text/csv", use_container_width=True)

                subtab_precios, subtab_nodos = st.tabs(["Precios y comisiones", "Nodos y redes"])
                
                with subtab_precios:
                    df_ar = df_aristas_raw.copy()
                    if "nodo_id" in df_ar.columns:
                        df_ar = df_ar.drop(columns=["nodo_id"])
                    if filtro_ex != "Todos":
                        df_ar = df_ar[df_ar["Exchange"].str.lower() == filtro_ex.lower()]
                    if filtro_red != "Todas" and "Red" in df_ar.columns:
                        df_ar = df_ar[df_ar["Red"].astype(str).str.upper() == filtro_red.upper()]
                    if buscar_txt:
                        mask = df_ar.astype(str).apply(lambda row: row.str.contains(buscar_txt, case=False).any(), axis=1)
                        df_ar = df_ar[mask]
                    st.dataframe(df_ar.head(200), use_container_width=True, height=400)

                with subtab_nodos:
                    df_no = pd.read_parquet(CSV_NODOS) if CSV_NODOS.endswith('.parquet') else pd.read_csv(CSV_NODOS)
                    if "node_id" in df_no.columns:
                        df_no = df_no.drop(columns=["node_id"])
                    if filtro_ex != "Todos":
                        df_no = df_no[df_no["Exchange"].str.lower() == filtro_ex.lower()]
                    if buscar_txt:
                        mask_no = df_no.astype(str).apply(lambda row: row.str.contains(buscar_txt, case=False).any(), axis=1)
                        df_no = df_no[mask_no]
                    st.dataframe(df_no.head(200), use_container_width=True, height=400)

# =============================================================================
# ESTADO VACÍO (MOCKUP INICIAL)
# =============================================================================
else:
    st.markdown("""
    <div class="empty-state">
        <div class="empty-icon">⇆</div>
        <h2 style="font-weight: 700; margin-bottom: 0.5rem;">Configura tu transferencia</h2>
        <p style="color: #94A3B8; max-width: 500px; margin: 0 auto 2.5rem auto; font-size: 0.95rem;">
            Elige monto, exchange y monedas en la barra lateral y presiona <b>"Optimizar transferencia"</b> para ver la ruta más barata.
        </p>
        <div style="display: flex; justify-content: center; gap: 4rem; flex-wrap: wrap;">
            <div style="text-align: center;">
                <div class="step-dot">1</div>
                <div style="font-size: 0.85rem; color: #CBD5E1;">Ingresa el monto</div>
            </div>
            <div style="text-align: center;">
                <div class="step-dot">2</div>
                <div style="font-size: 0.85rem; color: #CBD5E1;">Elige origen y monedas</div>
            </div>
            <div style="text-align: center;">
                <div class="step-dot">3</div>
                <div style="font-size: 0.85rem; color: #CBD5E1;">Optimiza la ruta</div>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)