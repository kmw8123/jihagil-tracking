// Local, nonpersistent Chromium session. No remote resources or navigation.
const {app,BrowserWindow,session,protocol}=require('electron')
const {readFileSync}=require('node:fs')
const {join}=require('node:path')
protocol.registerSchemesAsPrivileged([{scheme:'lab',privileges:{standard:true,secure:true,supportFetchAPI:true}}])
const root=process.cwd()
app.disableHardwareAcceleration()
const allow=new Set(['position-lab-map.json',...['gangnam-navmesh-manifest.json','gangnam-navmesh.bin',
 'gangnam-navmesh-stepfree.bin','gangnam-isometric-catalog.json','gangnam-facility-access.json',
 'gangnam-display-surfaces.json'].map(k=>'models/'+k)])
function done(status,msg){process.stdout.write(msg+'\n',()=>app.exit(status))}
process.on('uncaughtException',e=>done(1,'Host exception '+String(e.message).slice(0,120)))
app.whenReady().then(async()=>{
 setTimeout(()=>done(1,'No renderer response'),65000)
 const input=JSON.parse(readFileSync(0,'utf8'))
 const isolated=session.fromPartition('stream-audit',{cache:false})
 isolated.setPermissionRequestHandler((_,__,callback)=>callback(false))
 isolated.webRequest.onBeforeRequest((details,callback)=>callback({cancel:!details.url.startsWith('lab://test/')}))
 const replies={'index.html':['text/html','<!doctype html><meta charset="utf-8"><script type="module" src="./check.js"></script>'],
   'check.js':['text/javascript',input.js],'records.json':['application/json',JSON.stringify(input.records)]}
 isolated.protocol.handle('lab',request=>{
   const k=new URL(request.url).pathname.substring(1)
   if(Object.hasOwn(replies,k)){
     const [type,data]=replies[k]
     return new Response(data,{headers:{'Content-Type':type+'; charset=utf-8'}})
   }
   if(!allow.has(k))return new Response(null,{status:404})
   return new Response(readFileSync(join(root,'public',k)))
 })
 const win=new BrowserWindow({show:false,width:420,height:840,
     webPreferences:{session:isolated,sandbox:true,contextIsolation:true,nodeIntegration:false,backgroundThrottling:false}})
 win.webContents.setWindowOpenHandler(()=>({action:'deny'}))
 win.webContents.on('console-message',({message,level})=>{
   if(typeof message!=='string')return
   if(message.startsWith('AUDIT_DONE '))done(0,message)
   if(message.startsWith('AUDIT_ERROR '))done(1,message.slice(0,190))
   if(level==='error'&&!message.startsWith('AUDIT_'))process.stderr.write(message.slice(0,140)+'\n')
 })
 win.webContents.on('render-process-gone',()=>done(1,'Renderer stopped'))
 await win.loadURL('lab://test/index.html?android=1&gpsPrototype=1')
}).catch(e=>done(1,'Electron entry '+e.message.slice(0,140)))
