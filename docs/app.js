'use strict';
const $ = id => document.getElementById(id);
const pct = n => (n*100).toFixed(1)+'%';
const meter = fraction => '<div class="meter"><i style="width:'+pct(Math.max(0,Math.min(1,fraction)))+'"></i></div>';
const pills = items => '<div class="chips">'+items.map(x=>'<span class="pill">'+x+'</span>').join('')+'</div>';
function presets(items, field, run) {
  items.forEach(([name,value]) => {
    const button = document.createElement('button');
    button.textContent = name;
    button.onclick = () => { $(field).value = value; run(); };
    $('presets').append(button);
  });
}
// Smoothed TF-IDF on word unigrams and adjacent pairs.
function terms(text, stop=null, single=false) {
  const words = (text.toLowerCase().match(/[\p{L}\p{N}_]+/gu)||[])
    .filter(w => (single || w.length>1) && !stop?.has(w));
  return words.concat(words.slice(1).map((w,i)=>words[i]+' '+w));
}
function vector(tokens,idf) {
  const out=new Map();
  for(const word of tokens) if(idf.has(word)) out.set(word,(out.get(word)||0)+idf.get(word));
  const norm = Math.sqrt([...out.values()].reduce((s,x)=>s+x*x,0))||1;
  out.forEach((v,k)=>out.set(k,v/norm));
  return out;
}
function fit(docs, tokenize) {
  const df = new Map();
  for(const doc of docs) for(const w of new Set(tokenize(doc))) df.set(w,(df.get(w)||0)+1);
  df.forEach((n,w)=>df.set(w,1+Math.log((1+docs.length)/(1+n))));
  return text=>vector(tokenize(text),df);
}
function dot(a,b) {
  let total=0;
  a.forEach((v,w)=>total+=v*(b.get(w)||0));
  return total;
}

const idf=new Map(data.terms.map((t,i)=>[t,data.idf[i]]));
const weights=new Map(data.terms.map((t,i)=>[t,data.weights[i]]));
function predict() {
  const v=vector(terms($('text').value),idf);
  if(!v.size){ $('result').textContent='No training terms matched. Try one of the examples.'; return; }
  const p=1/(1+Math.exp(-data.bias-dot(v,weights)));
  const top=[...v].sort(([a,x],[b,y])=>Math.abs(y*weights.get(b))-Math.abs(x*weights.get(a))).slice(0,6);
  $('result').innerHTML=data.labels.map((label,i)=>{
    const n=i?p:1-p;
    return '<div class="row"><h2>'+label+'</h2><b>'+pct(n)+'</b></div>'+meter(n);
  }).join('')+'<article><h3>Strongest matching terms</h3>'+pills(top.map(x=>x[0]))+
    '<p>Common terms in this tiny dataset can shift the result even if the meaning stays the same.</p></article>';
}
$('text').value=data.examples[0];
presets([['Council meeting',data.examples[0]],['Miracle cure',data.examples[1]]],'text',predict);
$('text').oninput=predict;
predict();
