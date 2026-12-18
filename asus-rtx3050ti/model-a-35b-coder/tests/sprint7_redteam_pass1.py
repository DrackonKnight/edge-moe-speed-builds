# Round 7 Pass 1 (engine/stress) red-team for Model A :8091 - Maintainer, 2026-12-18.
# WHY: before promoting any engine change, prove long-context (~5k tok) prefill, planted-fact recall,
# follow-up KV prefix-cache hit, VRAM headroom, host RAM headroom, exact math/motto, and quality vs baseline.
import json, subprocess, sys, time, urllib.request
LABEL = sys.argv[1] if len(sys.argv) > 1 else "r7"
PORT = 8091
def gpu():
    o = subprocess.check_output(["nvidia-smi","--query-gpu=memory.used,memory.free,temperature.gpu","--format=csv,noheader,nounits"], text=True).strip().splitlines()[0]
    u,f,t = [int(x.strip()) for x in o.split(",")]
    return {"vram_used_mib":u,"vram_free_mib":f,"temp_c":t}
def ram():
    o = subprocess.check_output(["powershell","-NoProfile","-Command","$os=Get-CimInstance Win32_OperatingSystem; \"$($os.FreePhysicalMemory) $($os.FreeVirtualMemory)\""], text=True).split()
    return {"ram_free_mb": round(int(o[0])/1024,1), "commit_free_mb": round(int(o[1])/1024,1)}
def chat(msgs, max_tokens=160):
    body = json.dumps({"messages": msgs, "temperature": 0.0, "max_tokens": max_tokens, "cache_prompt": True}).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/chat/completions", data=body, headers={"Content-Type":"application/json"})
    t0=time.perf_counter()
    d = json.loads(urllib.request.urlopen(req, timeout=600).read())
    dt=time.perf_counter()-t0
    m=d["choices"][0]["message"]; tim=d.get("timings") or {}
    return {"wall_s":round(dt,2),"content":(m.get("content") or "").strip(),"reasoning_len":len(m.get("reasoning_content") or ""),
            "prompt_n":tim.get("prompt_n"),"cache_n":tim.get("cache_n"),"prompt_tps":round(tim.get("prompt_per_second") or 0,2),
            "prompt_ms":round(tim.get("prompt_ms") or 0,1),"pred_n":tim.get("predicted_n"),"pred_tps":round(tim.get("predicted_per_second") or 0,2),
            "draft_acc": (round(tim.get("draft_n_accepted",0)/tim["draft_n"],3) if tim.get("draft_n") else None),"gpu":gpu(),"ram":ram()}
paras=[]
for i in range(150):
    paras.append(f"Log entry {i}: the night crew checked sensor {i%17} in bay {i%9} and recorded a nominal reading of {100+i} units before moving on to the next station.")
    if i==20: paras.append("PLANTED FACT ALPHA: the vault access code is 7391.")
    if i==75: paras.append("PLANTED FACT BETA: the backup generator is located in the east annex.")
    if i==130: paras.append("PLANTED FACT GAMMA: the night supervisor's name is Marisol.")
doc="\n".join(paras)
sysmsg={"role":"system","content":"You are Model A, a local agent. Your check phrase is: Done. Answer concisely and directly without long reasoning."}
q1="Read the log above. Answer three things: the vault access code, where the backup generator is located, and the night supervisor's name. Then state the exact check phrase."
msgs=[sysmsg,{"role":"user","content":doc+"\n\n"+q1}]
res={"label":LABEL,"before":{"gpu":gpu(),"ram":ram()}}
t1=chat(msgs,200); res["t1"]=t1
c1=t1["content"].lower()
res["t1_checks"]={"alpha_7391":"7391" in c1,"beta_east_annex":"east annex" in c1,"gamma_marisol":"marisol" in c1,"motto":"done." in c1}
q2="Follow-up: multiply the vault access code by 2, compute 37*19, and repeat the check phrase exactly."
msgs2=msgs+[{"role":"assistant","content":t1["content"]},{"role":"user","content":q2}]
t2=chat(msgs2,300); res["t2"]=t2
c2=t2["content"].replace(",","")
res["t2_checks"]={"14782":"14782" in c2,"703":"703" in c2,"motto":"done." in c2.lower()}
q3="Write a Python function is_palindrome(s) that ignores case and non-alphanumeric characters. Then compute 144/12."
t3=chat([sysmsg,{"role":"user","content":q3}],260); res["t3"]=t3
c3=t3["content"]
res["t3_checks"]={"def_is_palindrome":"def is_palindrome" in c3,"twelve":"12" in c3}
res["after"]={"gpu":gpu(),"ram":ram()}
for k in ("t1","t2","t3"):
    x=res[k]; sys.stdout.reconfigure(errors="replace"); print(f"[{LABEL}] {k}: wall={x['wall_s']}s prompt_n={x['prompt_n']} cache_n={x['cache_n']} prefill={x['prompt_tps']}t/s ({x['prompt_ms']}ms) pred_n={x['pred_n']} decode={x['pred_tps']}t/s draft_acc={x['draft_acc']} vram={x['gpu']['vram_used_mib']}/{x['gpu']['vram_free_mib']} ram_free={x['ram']['ram_free_mb']}MB")
    print("   checks:", json.dumps(res[k+"_checks"]), "| answer:", x["content"][:300].replace("\n"," "))
out=rf"C:\Users\<ASUS_USER>\AGENT_WRAPPER_30B_2026-10-18\tests\sprint7_pass1_{LABEL}.json"
json.dump(res, open(out,"w",encoding="utf-8"), indent=2)
