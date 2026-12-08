const form=document.getElementById("chat-form");
const input=document.getElementById("prompt");
const list=document.getElementById("messages");
const send=document.getElementById("send");
const statusEl=document.getElementById("status");
const passwordInput=document.getElementById("access-password");
passwordInput.value=sessionStorage.getItem("qwenAppPassword")||"";
passwordInput.addEventListener("input",()=>sessionStorage.setItem("qwenAppPassword",passwordInput.value));
function authHeaders(extra={}){return {...extra,"X-App-Password":passwordInput.value}}
const conversationId="main";

function bubble(role,text){
  const el=document.createElement("div");
  el.className="bubble "+role;
  el.textContent=text;
  list.appendChild(el);
  list.scrollTop=list.scrollHeight;
  return el;
}
function removeWelcome(){
  const w=list.querySelector(".welcome");
  if(w) w.remove();
}
async function load(){
  try{
    const h=await fetch("/api/health").then(r=>r.json());
    statusEl.textContent=h.model_configured&&h.endpoint_configured?"الخادم جاهز":"بانتظار إعداد Qwen";
    statusEl.className="status "+(h.model_configured&&h.endpoint_configured?"ok":"");
    const data=await fetch("/api/history?conversation_id="+conversationId,{headers:authHeaders()}).then(r=>r.json());
    if(data.messages.length){
      removeWelcome();
      data.messages.forEach(m=>bubble(m.role==="user"?"user":"assistant",m.content));
    }
  }catch(e){
    statusEl.textContent="تعذر الوصول إلى الخادم";
    statusEl.className="status bad";
  }
}
form.addEventListener("submit",async e=>{
  e.preventDefault();
  const message=input.value.trim();
  if(!message||send.disabled)return;
  removeWelcome();
  bubble("user",message);
  input.value="";
  input.style.height="auto";
  send.disabled=true;
  const pending=bubble("assistant","يفكر…");
  try{
    const res=await fetch("/api/chat",{method:"POST",headers:authHeaders({"Content-Type":"application/json"}),body:JSON.stringify({message,conversation_id:conversationId})});
    const data=await res.json();
    if(!res.ok) throw new Error(data.detail||"حدث خطأ");
    pending.textContent=data.reply;
  }catch(err){
    pending.textContent=err.message;
    pending.classList.add("error");
  }finally{
    send.disabled=false;
    input.focus();
    list.scrollTop=list.scrollHeight;
  }
});
input.addEventListener("input",()=>{input.style.height="auto";input.style.height=Math.min(input.scrollHeight,160)+"px"});
input.addEventListener("keydown",e=>{if(e.key==="Enter"&&!e.shiftKey){e.preventDefault();form.requestSubmit()}});
load();