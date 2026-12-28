// Optional, fail-closed, research-only view for Landing. No routing consumer.
const record='30a2286c1791779ee91886f8e6e111d2bfb9f3da2ea99cc13a46c80023f4cb23'
async function hash(text){
  const digest=await globalThis.crypto.subtle.digest('SHA-256',new TextEncoder().encode(text))
  return [...new Uint8Array(digest)].map(x=>x.toString(16).padStart(2,'0')).join('')
}
export async function landingView(links,evidence){
  // Freeze the inputs as JSON before the asynchronous hash checks. The graph
  // digest covers other links too, so no alternative landing may be dropped.
  const proofText=JSON.stringify(evidence),mapText=JSON.stringify(links)
  if(await hash(proofText)!==record)throw Error('Unapproved landing record')
  const proof=JSON.parse(proofText)
  if(await hash(mapText)!==proof.inventorySha256)throw Error('Changed Gangnam inventory')
  const verified=new Set(proof.approved)
  return JSON.parse(mapText).map(l=>{
    if(!verified.has(l.id))return l
    // This ordered pair is a pair of observation anchors, never a walkable
    // segment. No cabin, intermediate height or interpolated path is supplied.
    return {...l,points:[l.from.point.slice(),l.to.point.slice()],
      provenance:'documented-landings',sourcePathProvenance:l.provenance,
      observationOnly:true,routeEligible:false,operationVerified:false,fieldVerified:false}
  })
}
