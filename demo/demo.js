"use strict";
// Original code-native illustration; no fetch, no backend, no model or user data.
const $=id=>document.getElementById(id);
const button=$("play"),progress=$("progress"),stage=$("stage");
let timer=null,started=0;
function draw(percent) {
 const p=Math.min(100,Math.max(0,percent)),travel=Math.min(1,p/32)*125;
 $("a").setAttribute("transform","translate("+travel+" 0)");
 $("b").setAttribute("transform","translate("+(-travel)+" 0)");
 $("egg").style.opacity=p>=32&&p<85?"1":"0";
 $("child").style.opacity=p>=85?"1":"0";
 progress.value=p;
 stage.textContent=p<32?"Courtship: matching geometries":p<85?"Incubation: illustrative weight arithmetic":"Hatched: simulated only";
}
button.addEventListener("click",()=>{
 if(timer!==null){clearInterval(timer);timer=null;button.textContent="Simulate courtship";draw(0);stage.textContent="Ready: illustration only";return;}
 started=Date.now();button.textContent="Stop demonstration";
 draw(0);
 timer=setInterval(()=>{const p=(Date.now()-started)/120;
 draw(p);
 if(p>=100){clearInterval(timer);timer=null;button.textContent="Simulate again";stage.textContent="Illustration complete — no model was merged.";}},100);
});
