# -*- coding: utf-8 -*-
# App de Estatística — Dados Discretos
# Rode com: streamlit run app_estatistica.py

import io
import math
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

# ===================== CSS =====================
st.markdown("""
<style>
:root{
  --primary:#2563EB;
  --bg:#F7F9FC;
  --card:#FFFFFF;
  --text:#0F172A;
  --muted:#64748B;
  --ring:#93C5FD;
}
.main .block-container{max-width:1100px; padding-top:1rem; padding-bottom:4rem;}
h1,h2,h3{letter-spacing:.2px;}
h1{font-weight:800;}
h2{font-weight:700;}
h3{font-weight:600; color:var(--muted);}
.stButton>button{
  background:var(--primary)!important; color:#fff!important; border:none!important;
  border-radius:12px!important; padding:.6rem 1rem!important; font-weight:600!important;
  box-shadow:0 2px 8px rgba(37,99,235,.18)!important;
}
.stButton>button:hover{filter:brightness(.95); box-shadow:0 4px 14px rgba(37,99,235,.25)!important;}
.stButton>button:focus{outline:3px solid var(--ring)!important;}
[role="tab"]{
  border:1px solid #eaeef5!important; background:var(--card)!important; color:var(--text)!important;
  border-radius:10px 10px 0 0!important; padding:.5rem .9rem!important;
}
[role="tab"][aria-selected="true"]{
  border-bottom-color:transparent!important; background:#EEF2FF!important;
  color:#1E293B!important; font-weight:700!important;
}
.stDataFrame, .stTable{
  border-radius:12px!important; overflow:hidden!important;
  box-shadow:0 1px 8px rgba(15,23,42,.06); border:1px solid #eaeef5;
}
section[data-testid="stSidebar"] { width:380px!important; }
footer{visibility:hidden;}
</style>
""", unsafe_allow_html=True)

# ===================== CONFIG =====================
st.set_page_config(page_title="App de Estatística — Dados Discretos", layout="wide")
st.title("📊 App de Estatística — Dados Discretos")
st.caption("Cole ou carregue os dados e veja todas as medidas estatísticas (fi, Fac, fr, Frac, Média, Mediana, Moda, Variância, Desvio-padrão, CV).")

# ===================== FUNÇÕES =====================
def parse_numbers(text: str):
    if not text: return []
    raw = text.replace(";", " ").replace("\t"," ").replace("\n"," ").strip()
    tokens = [t.strip().replace(",", ".") for t in raw.split(" ") if t.strip()]
    vals = []
    for t in tokens:
        try:
            v = float(t)
            vals.append(int(v) if v.is_integer() else v)
        except ValueError: pass
    return vals

def frequency_table_with_formulas(vals, rotulo="Valor"):
    s = pd.Series(vals); vc = s.value_counts().sort_index()
    df = vc.rename_axis(rotulo).reset_index(name="fi"); N = int(df["fi"].sum())
    df["fr"] = df["fi"]/N; df["Fac"] = df["fi"].cumsum(); df["Frac"] = df["fr"].cumsum()
    fr_passo, fac_expr, frac_expr, posicoes = [],[],[],[]
    fac_ant, frac_ant = 0,0
    for _,r in df.iterrows():
        fi=int(r["fi"]); fr=float(r["fr"])
        fr_passo.append(f"{fi}/{N}")
        fac_expr.append(f"{fac_ant}+{fi}")
        frac_expr.append(f"{frac_ant:.4f}+{fr:.4f}")
        fac_ant+=fi; frac_ant+=fr
    df["fr = fi/N (passo)"]=fr_passo; df["Fac_ant + fi (passo)"]=fac_expr; df["Frac_ant + fr (passo)"]=frac_expr
    fac_ant=0
    for _,r in df.iterrows():
        fac=int(r["Fac"]); ini,fim=fac_ant+1,fac
        posicoes.append(f"{ini}ª" if ini==fim else f"{ini}ª a {fim}ª"); fac_ant=fac
    df["Posições"]=posicoes; df["fr (%)"]=(df["fr"]*100).round(2); df["Frac (%)"]=(df["Frac"]*100).round(2)
    return df,N

def tabela_media(ft,rotulo):
    t=ft[[rotulo,"fi"]].copy().rename(columns={rotulo:"xi"}); t["xi*fi"]=t["xi"]*t["fi"]
    soma_fi=int(t["fi"].sum()); soma_xifi=float(t["xi*fi"].sum()); media=soma_xifi/soma_fi
    total=pd.DataFrame({"xi":["Σ"],"fi":[soma_fi],"xi*fi":[soma_xifi]}); t=pd.concat([t,total],ignore_index=True)
    return t,soma_fi,soma_xifi,media

def mediana_detalhada(ft,rotulo):
    t=ft[[rotulo,"fi","Fac","Posições"]].copy().rename(columns={rotulo:"xi"}); N=int(t["fi"].sum()); Em=(N+1)/2
    def valor_na_posicao(rank): return float(t[t["Fac"]>=rank].iloc[0]["xi"])
    if N%2==0:
        r1=int(N/2); r2=r1+1; x1=valor_na_posicao(r1); x2=valor_na_posicao(r2); Me=(x1+x2)/2
        info={"N":N,"Em":Em,"par_ou_impar":"par","r1":r1,"r2":r2,"x1":x1,"x2":x2,"Me":Me}
    else:
        r=int(Em); x=valor_na_posicao(r); Me=x
        info={"N":N,"Em":Em,"par_ou_impar":"ímpar","r1":r,"r2":None,"x1":x,"x2":None,"Me":Me}
    return t,info

def moda_detalhada(ft,rotulo):
    t=ft[[rotulo,"fi"]].copy().rename(columns={rotulo:"xi"}); fi_max=int(t["fi"].max())
    if t["fi"].nunique()==1: return t.assign(**{"é moda?":False}),[],"amodal",fi_max
    modas=t.loc[t["fi"]==fi_max,"xi"].tolist(); k=len(modas)
    nomes={1:"unimodal",2:"bimodal",3:"trimodal",4:"tetramodal"}; classificacao=nomes.get(k,f"{k}-modal")
    return t.assign(**{"é moda?":t["fi"]==fi_max}),modas,classificacao,fi_max

def variancia_agrupada(ft,rotulo,tipo="Amostral (÷ N-1)"):
    t=ft[[rotulo,"fi"]].copy().rename(columns={rotulo:"xi"}); N=int(t["fi"].sum()); xbar=(t["xi"]*t["fi"]).sum()/N
    t["xi - x̄"]=t["xi"]-xbar; t["(xi - x̄)²"]=(t["xi"]-xbar)**2; t["(xi - x̄)²·fi"]=t["(xi - x̄)²"]*t["fi"]
    soma_quad_fi=float(t["(xi - x̄)²·fi"].sum())
    if tipo.startswith("Amostral"): var=soma_quad_fi/(N-1) if N>1 else float("nan"); divisor_label=f"{N}-1"; vsym,dsym="s^2","s"
    else: var=soma_quad_fi/N if N>0 else float("nan"); divisor_label=f"{N}"; vsym,dsym="σ^2","σ"
    dp=math.sqrt(var) if var==var else float("nan")
    info={"N":N,"xbar":xbar,"soma_quad_fi":soma_quad_fi,"var":var,"dp":dp,"divisor_label":divisor_label,"var_symbol":vsym,"dp_symbol":dsym}
    return t,info

# ===================== SIDEBAR =====================
st.sidebar.header("Entrada de dados")
rotulo_valor=st.sidebar.text_input("Rótulo da variável",value="Temp [°C]")
unidade=st.sidebar.text_input("Unidade (opcional)",value="°C")
tipo_dp=st.sidebar.selectbox("Tipo de variância/DP",["Amostral (÷ N-1)","Populacional (÷ N)"])
exemplo="22 15 15 16 16 16 17 22 10 16 16 15 15 16 16 16 16 17 16 17 17 10 15 16 15 16 16 17 17 15 16 16 17 17 16 17 10 15"
txt=st.sidebar.text_area("Cole números",value=exemplo,height=140)
up=st.sidebar.file_uploader("ou CSV (uma coluna numérica)",type=["csv"])
col_name=None; df_csv=None
if up is not None:
    try:
        df_csv=pd.read_csv(up); st.sidebar.dataframe(df_csv.head(),use_container_width=True)
        num_cols=[c for c in df_csv.columns if pd.api.types.is_numeric_dtype(df_csv[c])]
        if num_cols: col_name=st.sidebar.selectbox("Coluna numérica:",num_cols)
        else: st.sidebar.warning("Nenhuma coluna numérica detectada.")
    except Exception as e: st.sidebar.error(f"Erro ao ler CSV: {e}")
processar=st.sidebar.button("Processar dados",type="primary")

# ===================== MAIN =====================
if processar:
    if df_csv is not None and col_name is not None: vals=df_csv[col_name].dropna().tolist()
    else: vals=parse_numbers(txt)
    if not vals: st.error("Não encontrei números válidos."); st.stop()
    st.session_state["ordenados"]=sorted(vals)
    ft,N=frequency_table_with_formulas(st.session_state["ordenados"],rotulo=rotulo_valor)
    st.session_state["ft"]=ft; st.session_state["N"]=N; st.session_state["rotulo"]=rotulo_valor
    st.success(f"Processado! N={N} observações.")

if "ft" in st.session_state:
    ft=st.session_state["ft"]; N=st.session_state["N"]; rotulo=st.session_state["rotulo"]; ordenados=st.session_state["ordenados"]

    tabs=st.tabs(["Dados Base","Frequências","Média","Mediana","Moda","Dispersão (Var/DP/CV)"])
    with tabs[0]:
        st.subheader("Dados em ordem crescente"); st.write(ordenados)
        st.subheader("Tabela base"); st.dataframe(ft,use_container_width=True)
    with tabs[1]:
        st.subheader("fi / Fac / fr / Frac"); st.dataframe(ft,use_container_width=True)
    with tabs[2]:
        st.subheader("Média aritmética"); t_media,N_tot,soma_xifi,media=tabela_media(ft,rotulo)
        st.dataframe(t_media,use_container_width=True); st.success(f"Média = {media:.2f}{unidade}")
    with tabs[3]:
        st.subheader("Mediana (Me)"); tabela_pos,med=mediana_detalhada(ft,rotulo)
        st.dataframe(tabela_pos,use_container_width=True); st.success(f"Mediana = {med['Me']:.2f}{unidade}")
    with tabs[4]:
        st.subheader("Moda (Mo)"); tabela_moda,modas,classe,fi_max=moda_detalhada(ft,rotulo)
        st.dataframe(tabela_moda,use_container_width=True)
        if not modas: st.info("Amostra amodal.")
        else: st.success(f"Moda = {modas} → {classe}")
    with tabs[5]:
        st.subheader("Variância, Desvio-padrão e CV")
        t_var,info=variancia_agrupada(ft,rotulo,tipo=tipo_dp)
        st.dataframe(t_var[["xi","fi","(xi - x̄)²·fi"]],use_container_width=True)
        st.success(f"{info['var_symbol']}={info['var']:.2f} • {info['dp_symbol']}={info['dp']:.2f}{unidade}")
        cv=(info['dp']/info['xbar'])*100 if info['xbar']!=0 else float("nan")
        st.success(f"CV={cv:.2f}%")
