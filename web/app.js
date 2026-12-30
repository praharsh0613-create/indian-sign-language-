const $ = (id) => document.getElementById(id);
const nav = [...document.querySelectorAll('.nav-item')];
const views = [...document.querySelectorAll('.view')];
const names = {live:'Live translator',upload:'Video translation',library:'Sign library',personal:'My signs'};
const LIVE_RECORDING_LIMIT = 110 * 1024 * 1024;
let signItems = [], personalItems = [], mediaStream = null, liveOn = false, liveAnalyzing = false;
let currentRecorder = null, recordingDone = null, recordingTimer = null, recordingStartedAt = 0;
let currentWord = '', currentConfidence = 0, liveWords = [];
let uploadFile = null, uploadObjectUrl = null, uploadPredictedWord = '', toastTimer;

function toast(message){const t=$('toast');t.textContent=message;t.classList.add('show');clearTimeout(toastTimer);toastTimer=setTimeout(()=>t.classList.remove('show'),2600)}
function setStatus(id,message,error=false){const el=$(id);el.textContent=message;el.classList.toggle('error',error)}
function speakText(text){
  const phrase=String(text||'').trim();
  if(!phrase)return;
  if(!('speechSynthesis' in window)||!('SpeechSynthesisUtterance' in window)){toast('Speech playback is not supported in this browser.');return}
  window.speechSynthesis.cancel();
  const utterance=new SpeechSynthesisUtterance(phrase);utterance.lang='en-IN';utterance.rate=.92;
  window.speechSynthesis.speak(utterance);
}
function setView(key){
  if(liveOn && key!=='live') void stopLive(false);
  nav.forEach(b=>b.classList.toggle('active',b.dataset.view===key));
  views.forEach(v=>v.classList.toggle('active',v.id===`view-${key}`));
  $('crumb-current').textContent=names[key]; history.replaceState(null,'',`#${key}`);
  if(key==='library'&&!signItems.length) loadSigns();
  if(key==='personal') loadPersonal();
}
nav.forEach(b=>b.addEventListener('click',()=>setView(b.dataset.view)));
window.addEventListener('hashchange',()=>{const key=location.hash.slice(1);if(names[key])setView(key)});

async function loadHealth(){
  try{
    const r=await fetch('/api/health');const h=await r.json();
    if(!r.ok||!h.ready)throw new Error('Dataset or checkpoint did not load');
  }catch(e){toast(`Could not load the project data: ${e.message}`)}
}

function renderLiveWords(){
  const host=$('live-words');host.replaceChildren();
  $('speak-sentence').disabled=!liveWords.length;
  $('undo-word').disabled=!liveWords.length;
  if(!liveWords.length){const empty=document.createElement('span');empty.className='empty-word';empty.textContent='Your signs will appear here';host.append(empty);return}
  liveWords.forEach(w=>{const chip=document.createElement('span');chip.className='word-chip';chip.textContent=w;host.append(chip)});
}
function addCurrentWord(){
  const word=currentWord.trim();
  if(!word||word==='—'||currentConfidence<.55)return;
  liveWords.push(word);renderLiveWords();
}
function updatePrediction(result){
  currentWord=result.word;currentConfidence=result.confidence;
  $('live-prediction').textContent=result.word;
  $('live-prediction-confidence').textContent=`${Math.round(result.confidence*100)}%`;
  $('live-confidence').textContent=`${Math.round(result.confidence*100)}%`;
  $('confidence-bar').style.width=`${Math.max(0,Math.min(100,result.confidence*100))}%`;
  $('frame-count').textContent=`${result.sampled_frames||30} frames analyzed`;
  $('camera-hint').textContent=result.confidence>=.55?'Sign recognized and added to the sentence.':'Low confidence · the predicted word was not added to the sentence.';
  $('speak-live-sign').disabled=!result.word;
  if(result.confidence>=.55)addCurrentWord();
}
function mediaOptions(){
  const types=['video/mp4;codecs=h264','video/mp4','video/webm;codecs=vp9','video/webm;codecs=vp8','video/webm'];
  const mimeType=types.find(t=>MediaRecorder.isTypeSupported(t));return mimeType?{mimeType}:{};
}
async function sendClip(blob,filename='live-sign.webm'){
  const form=new FormData();form.append('file',blob,filename);
  const response=await fetch('/api/predict',{method:'POST',body:form});
  const data=await response.json();if(!response.ok)throw new Error(data.detail||'Could not analyze the video');return data;
}
function formatDuration(milliseconds){
  const seconds=Math.floor(milliseconds/1000),minutes=Math.floor(seconds/60);
  return `${String(minutes).padStart(2,'0')}:${String(seconds%60).padStart(2,'0')}`;
}
async function startLive(){
  if(liveOn||liveAnalyzing)return;
  $('camera-start').disabled=true;
  try{
    if(!navigator.mediaDevices?.getUserMedia)throw new Error('Camera access requires HTTPS or localhost in a supported browser.');
    if(!window.MediaRecorder)throw new Error('This browser cannot record camera video. Try a current version of Chrome or Edge.');
    mediaStream=await navigator.mediaDevices.getUserMedia({video:{width:{ideal:640},height:{ideal:480},facingMode:'user'},audio:false});
    $('camera-video').srcObject=mediaStream;await $('camera-video').play();
    const recorder=new MediaRecorder(mediaStream,mediaOptions()),chunks=[];let recordingError='',recordedBytes=0;
    recordingDone=new Promise(resolve=>{
      recorder.ondataavailable=e=>{
        if(!e.data||!e.data.size||recordingError)return;
        if(recordedBytes+e.data.size>LIVE_RECORDING_LIMIT){
          recordingError='Recording reached the 110 MB limit. Stop and record a shorter sign clip.';
          if(recorder.state==='recording')recorder.stop();
          setTimeout(()=>void stopLive(true),0);return;
        }
        recordedBytes+=e.data.size;chunks.push(e.data);
      };
      recorder.onerror=e=>{recordingError=e.error?.message||'Camera recording failed.';if(recorder.state==='recording')recorder.stop()};
      recorder.onstop=()=>resolve({blob:new Blob(chunks,{type:recorder.mimeType||'video/webm'}),error:recordingError});
    });
    currentRecorder=recorder;recorder.start(1000);liveOn=true;recordingStartedAt=Date.now();
    $('camera-stage').classList.add('has-video','running');$('camera-led').classList.add('on');$('camera-state').textContent='RECORDING';$('rec-tag').style.display='block';
    $('camera-stop').disabled=false;$('camera-placeholder').classList.add('hidden');
    $('camera-hint').textContent='Recording one sign. Press “Stop & predict” when you are finished.';$('frame-count').textContent='00:00 recorded';
    $('live-prediction').textContent='Recording…';$('live-prediction-confidence').textContent='';$('live-confidence').textContent='—';$('confidence-bar').style.width='0%';$('speak-live-sign').disabled=true;
    $('camera-start').innerHTML='<span>●</span> Recording…';
    clearInterval(recordingTimer);recordingTimer=setInterval(()=>{if(liveOn)$('frame-count').textContent=`${formatDuration(Date.now()-recordingStartedAt)} recorded`},250);
  }catch(e){
    if(currentRecorder?.state==='recording'){try{currentRecorder.stop()}catch{}}
    if(mediaStream){mediaStream.getTracks().forEach(t=>t.stop());mediaStream=null}
    currentRecorder=null;recordingDone=null;liveOn=false;
    $('camera-video').srcObject=null;$('camera-stage').classList.remove('has-video','running');$('camera-led').classList.remove('on');$('camera-state').textContent='CAMERA OFF';$('rec-tag').style.display='none';$('camera-placeholder').classList.remove('hidden');$('camera-start').disabled=false;$('camera-start').innerHTML='<span>●</span> Start';$('camera-stop').disabled=true;
    toast(e.name==='NotAllowedError'?'Allow camera access in the browser to start the live demo.':e.message);
  }
}
async function stopLive(analyze=true){
  if(!currentRecorder&&!mediaStream)return;
  const shouldAnalyze=analyze&&liveOn;
  liveOn=false;clearInterval(recordingTimer);recordingTimer=null;
  const recorder=currentRecorder,done=recordingDone;
  if(shouldAnalyze){liveAnalyzing=true;$('camera-state').textContent='ANALYZING';$('camera-hint').textContent='Finishing the recording…';$('camera-start').disabled=true}
  $('camera-stop').disabled=true;
  if(recorder&&recorder.state==='recording'){try{recorder.stop()}catch{}}
  let recording=null;
  try{if(done)recording=await done}catch(e){recording={error:e.message}}
  currentRecorder=null;recordingDone=null;
  if(mediaStream){mediaStream.getTracks().forEach(t=>t.stop());mediaStream=null}
  $('camera-video').srcObject=null;$('camera-stage').classList.remove('has-video','running');$('camera-led').classList.remove('on');$('rec-tag').style.display='none';$('camera-placeholder').classList.remove('hidden');
  if(!shouldAnalyze){
    $('camera-state').textContent='CAMERA OFF';$('camera-start').disabled=false;$('camera-start').innerHTML='<span>●</span> Start';$('camera-hint').textContent='Good lighting helps the model track hand landmarks.';$('frame-count').textContent='Ready for a clip';
    return;
  }
  $('camera-state').textContent='ANALYZING CLIP';$('camera-hint').textContent='Extracting landmarks and predicting the sign…';$('frame-count').textContent='Sampling 30 frames';
  try{
    if(recording?.error)throw new Error(recording.error);
    const blob=recording?.blob;if(!blob||blob.size<1200)throw new Error('The recording was too short. Record the sign again for a little longer.');
    if(blob.size>120*1024*1024)throw new Error('This recording is over 120 MB. Record a shorter sign clip.');
    const ext=(blob.type||'').includes('mp4')?'mp4':'webm';
    const result=await sendClip(blob,`live-sign.${ext}`);updatePrediction(result);if(result.confidence>=.55)speakText(result.word);
  }catch(e){currentWord='';currentConfidence=0;$('live-prediction').textContent='No sign detected';$('live-prediction-confidence').textContent='';$('live-confidence').textContent='—';$('confidence-bar').style.width='0%';$('speak-live-sign').disabled=true;$('camera-hint').textContent=e.message;$('frame-count').textContent='No prediction';toast(e.message)}
  finally{
    liveAnalyzing=false;$('camera-state').textContent='CAMERA OFF';$('camera-start').disabled=false;$('camera-start').innerHTML='<span>●</span> Start';$('camera-stop').disabled=true;
  }
}
$('camera-start').addEventListener('click',startLive);$('camera-stop').addEventListener('click',()=>void stopLive(true));
document.addEventListener('keydown',e=>{if(e.key==='/'&&!['INPUT','TEXTAREA'].includes(document.activeElement.tagName)&&$('view-library').classList.contains('active')){$('sign-search').focus();e.preventDefault()}});
$('speak-live-sign').addEventListener('click',()=>speakText(currentWord));
$('speak-sentence').addEventListener('click',()=>speakText(liveWords.join(' ')));
$('undo-word').addEventListener('click',()=>{if(liveWords.length){liveWords.pop();renderLiveWords();toast('Last word removed.')}});
$('clear-live').addEventListener('click',()=>{liveWords=[];renderLiveWords();window.speechSynthesis?.cancel()});
$('correct-word').addEventListener('click',()=>{const correction=$('manual-word').value.trim();if(!correction||!liveWords.length){toast('Add a recognized word, then enter its correction.');return}liveWords[liveWords.length-1]=correction;$('manual-word').value='';renderLiveWords();toast('Latest word corrected.')});

function showUploadFile(file){
  uploadFile=file;if(uploadObjectUrl)URL.revokeObjectURL(uploadObjectUrl);uploadObjectUrl=URL.createObjectURL(file);
  uploadPredictedWord='';$('speak-upload-result').disabled=true;$('result-content').classList.add('hidden');$('result-empty').classList.remove('hidden');
  $('uploaded-video').src=uploadObjectUrl;$('uploaded-name').textContent=file.name;$('uploaded-size').textContent=`${(file.size/1024/1024).toFixed(1)} MB`;
  $('upload-preview').classList.remove('hidden');$('drop-zone').classList.add('hidden');$('translate-video').disabled=false;$('upload-enroll').classList.add('hidden');setStatus('upload-status','');setStatus('upload-enroll-status','');
}
$('video-file').addEventListener('change',e=>{const file=e.target.files[0];if(file)showUploadFile(file)});
$('drop-zone').addEventListener('dragover',e=>{e.preventDefault();$('drop-zone').classList.add('dragover')});
$('drop-zone').addEventListener('dragleave',()=>$('drop-zone').classList.remove('dragover'));
$('drop-zone').addEventListener('drop',e=>{e.preventDefault();$('drop-zone').classList.remove('dragover');const file=e.dataTransfer.files[0];if(file)showUploadFile(file)});
$('remove-upload').addEventListener('click',()=>{uploadFile=null;$('video-file').value='';$('upload-preview').classList.add('hidden');$('drop-zone').classList.remove('hidden');$('translate-video').disabled=true;$('upload-enroll').classList.add('hidden');if(uploadObjectUrl)URL.revokeObjectURL(uploadObjectUrl)});
$('translate-video').addEventListener('click',async()=>{
  if(!uploadFile)return;const btn=$('translate-video');btn.disabled=true;btn.innerHTML='<span class="spinner"></span> Analyzing clip…';setStatus('upload-status','Extracting hand and pose landmarks…');
  try{const result=await sendClip(uploadFile,uploadFile.name);renderUploadResult(result);if(result.confidence>=.55)speakText(result.word);setStatus('upload-status','Translation ready.')}
  catch(e){setStatus('upload-status',e.message,true)}finally{btn.disabled=false;btn.innerHTML='<span>✳</span> Translate video'}
});
function renderUploadResult(result){
  uploadPredictedWord=result.word||'';$('speak-upload-result').disabled=!uploadPredictedWord;
  $('prediction-source').textContent=result.custom_match?'MATCHED YOUR SIGN':'SIGN RECOGNITION RESULT';
  $('result-foot').textContent=result.custom_match?'Matched against your saved sign video examples. Add more varied examples with the same sign name to improve matching.':'Predicted by the ISL sign recognition model.';
  $('upload-sign-name').value=result.word;$('upload-enroll').classList.remove('hidden');
  $('result-empty').classList.add('hidden');$('result-content').classList.remove('hidden');$('result-word').textContent=result.word;$('result-confidence').textContent=`${Math.round(result.confidence*100)}%`;
  const host=$('alternates');host.replaceChildren();result.top_predictions.slice(1).forEach(p=>{const row=document.createElement('div');row.className='alternate-row';const word=document.createElement('strong');word.textContent=p.word;const meter=document.createElement('div');meter.className='alternate-meter';const fill=document.createElement('span');fill.style.width=`${p.confidence*100}%`;meter.append(fill);const percent=document.createElement('small');percent.textContent=`${Math.round(p.confidence*100)}%`;row.append(word,meter,percent);host.append(row)});
}
$('speak-upload-result').addEventListener('click',()=>speakText(uploadPredictedWord));
$('save-upload-sign').addEventListener('click',async()=>{
  if(!uploadFile){setStatus('upload-enroll-status','Choose and translate a video first.',true);return}
  const name=$('upload-sign-name').value.trim();
  if(!name){setStatus('upload-enroll-status','Enter a sign name.',true);return}
  const form=new FormData();form.append('name',name);form.append('notes','Enrolled from Video translation');form.append('file',uploadFile);
  const btn=$('save-upload-sign');btn.disabled=true;btn.innerHTML='<span class="spinner"></span> Extracting landmarks and saving…';setStatus('upload-enroll-status','');
  try{const r=await fetch('/api/personal-signs',{method:'POST',body:form});const d=await r.json();if(!r.ok)throw new Error(d.detail||'Could not enroll this sign');setStatus('upload-enroll-status',`Enrolled. Future clips can match ${d.name}; saved to dataset/${d.dataset_path}.`);toast('Custom sign saved for recognition.')}
  catch(e){setStatus('upload-enroll-status',e.message,true)}finally{btn.disabled=false;btn.innerHTML='＋ Save this sign for future recognition'}
});

async function loadSigns(){
  $('library-showing').textContent='Loading signs…';$('sign-grid').replaceChildren();
  try{const r=await fetch('/api/signs');if(!r.ok)throw new Error('Could not load the sign library');signItems=await r.json();$('library-count').textContent=signItems.length;
    const categories=[...new Set(signItems.map(x=>x.category))].sort();const select=$('category-filter');select.replaceChildren(new Option('All categories','all'),...categories.map(c=>new Option(c,c)));
    renderSigns();
  }catch(e){$('library-showing').textContent=e.message;toast(e.message)}
}
function renderSigns(){
  const query=$('sign-search').value.trim().toLowerCase(),category=$('category-filter').value;
  const filtered=signItems.filter(s=>(category==='all'||s.category===category)&&`${s.word} ${s.category}`.toLowerCase().includes(query));
  $('library-showing').textContent=`${filtered.length} of ${signItems.length} signs`;$('sign-grid').replaceChildren();
  filtered.forEach(s=>{
    const card=document.createElement('article');card.className='sign-card';
    const pic=document.createElement('div');pic.className='sign-preview';const img=document.createElement('img');img.loading='lazy';img.src=s.preview;img.alt=`Dataset video example of the ${s.word} sign`;img.addEventListener('error',()=>{img.remove();pic.textContent='Preview unavailable'});const cat=document.createElement('span');cat.className='category-chip';cat.textContent=s.category.toUpperCase();const clip=document.createElement('span');clip.className='clip-chip';clip.textContent='▶ EXAMPLE';pic.append(img,cat,clip);
    const body=document.createElement('div');body.className='sign-card-body';const title=document.createElement('h3');title.textContent=s.word;const info=document.createElement('p');info.textContent='Watch a dataset example';const foot=document.createElement('div');foot.className='sign-card-foot';const count=document.createElement('span');count.textContent=`${s.examples} CLIPS`;const save=document.createElement('button');save.textContent='＋ Add note';save.addEventListener('click',()=>{setView('personal');$('personal-name').value=s.word;$('personal-notes').value=`ISL dataset class · ${s.category}`});foot.append(count,save);body.append(title,info,foot);card.append(pic,body);$('sign-grid').append(card);
  });
}
$('sign-search').addEventListener('input',renderSigns);$('category-filter').addEventListener('change',renderSigns);

$('personal-file').addEventListener('change',e=>{
  const file=e.target.files[0];$('personal-file-name').textContent=file?.name||'Choose a video to attach';
});
$('personal-form').addEventListener('submit',async e=>{
  e.preventDefault();const name=$('personal-name').value.trim(),file=$('personal-file').files[0];if(!name||!file){setStatus('personal-status','Add a sign name and choose a video.',true);return}
  const form=new FormData();form.append('name',name);form.append('notes',$('personal-notes').value.trim());form.append('file',file);const btn=$('save-personal');btn.disabled=true;btn.innerHTML='<span class="spinner"></span> Saving to dataset…';setStatus('personal-status','');
  try{const r=await fetch('/api/personal-signs',{method:'POST',body:form});const d=await r.json();if(!r.ok)throw new Error(d.detail||'Could not save this sign');$('personal-form').reset();$('personal-file-name').textContent='Choose a video to attach';await loadPersonal();setStatus('personal-status',`Saved to dataset/${d.dataset_path}.`);toast('Your sign was saved to the dataset.')}
  catch(err){setStatus('personal-status',err.message,true)}finally{btn.disabled=false;btn.innerHTML='<span>＋</span> Save to My signs'}
});
async function loadPersonal(){
  try{const r=await fetch('/api/personal-signs');personalItems=await r.json();$('personal-count').textContent=personalItems.length;$('personal-list').replaceChildren();
    if(!personalItems.length){const empty=document.createElement('div');empty.className='personal-empty';empty.innerHTML='<span>＋</span><strong>Your sign collection starts here.</strong><p>Save a video example to keep your own signs close by.</p>';$('personal-list').append(empty);return}
    personalItems.forEach(item=>{const card=document.createElement('article');card.className='saved-sign';const video=document.createElement('video');video.controls=true;video.preload='none';video.src=item.video;const details=document.createElement('div');const title=document.createElement('h3');title.textContent=item.name;const notes=document.createElement('p');notes.textContent=item.notes||'Personal sign example';const path=document.createElement('small');path.textContent=item.dataset_path||item.filename||'';const date=document.createElement('small');date.textContent=new Date(item.saved_at).toLocaleDateString();details.append(title,notes,path,date);card.append(video,details);$('personal-list').append(card)});
  }catch(e){$('personal-list').textContent='Could not load your saved signs.'}
}

loadHealth();
if(names[location.hash.slice(1)])setView(location.hash.slice(1));


