// Gravity-referenced motion in the last 500 ms, using only available samples.
const norm=(a,b,c)=>Math.hypot(a,b,c)
export class Axis{
  constructor(){this.tick=0;this.vector=null;this.clear()}
  clear(){
    this.count=0;this.nGyro=0;this.vertical=0;this.vertical2=0;this.lateral2=0
    this.rotation2=0;this.valid=true
  }
  update({seconds,accel=[],gravity=[],gyro=[]}){
    if(seconds!==(this.tick+1)*.25)throw Error('Unexpected axis clock')
    this.tick++
    const current=r=>r[0]<=seconds&&r[0]>seconds-.2
    if(!gyro.length||!accel.length||!current(gyro.at(-1))||!current(accel.at(-1)))this.valid=false
    for(const [t,x,y,z] of gyro){
      if(t>seconds)throw Error('Future gyro sample')
      this.rotation2+=x*x+y*y+z*z
      this.nGyro++
    }
    let i=0
    for(const [t,x,y,z] of accel){
      if(t>seconds)throw Error('Future accelerometer sample')
      while(i<gravity.length&&gravity[i][0]<=t)this.vector=gravity[i++]
      if(!this.vector||t<this.vector[0]||t-this.vector[0]>=.2){this.valid=false;continue}
      const [,a,b,c]=this.vector
      const g=norm(a,b,c)
      if(!Number.isFinite(g)||g<.1){this.valid=false;continue}
      const along=(a*x+b*y+c*z)/g
      const v=along-9.81
      this.vertical+=v
      this.vertical2+=v*v
      this.lateral2+=Math.max(0,x*x+y*y+z*z-along*along)
      this.count++
    }
    if(gravity.length){
      if(gravity.at(-1)[0]>seconds)throw Error('Future gravity sample')
      this.vector=gravity.at(-1)
    }
    if(this.tick%2)return null
    const mean=this.vertical/this.count
    const quiet=this.valid&&Math.sqrt(this.lateral2/this.count)<=.25&&
        Math.sqrt(this.rotation2/this.nGyro)<=.15&&Math.sqrt(Math.max(0,this.vertical2/this.count-mean*mean))<=.25
    const signed=quiet&&Math.abs(mean)>=.18?Math.sign(mean):0
    this.clear()
    return {quiet,signed}
  }
}
