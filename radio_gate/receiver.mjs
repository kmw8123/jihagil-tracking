// One instance per walk. Only receipt flags are retained, never transmitter IDs.
const LONG = 40
const SHORT = 10
const STEP = .5
const clip = x => Math.max(0,Math.min(1,x))

export class RadioGate {
  #time = null
  #pulses = new Uint8Array(LONG)
  #cursor = 0
  #warmup = 0
  #recent = 0
  #count = 0
  #age = LONG * STEP

  #clear() {
    this.#pulses.fill(0)
    this.#cursor = this.#warmup = this.#recent = this.#count = 0
    this.#age = LONG * STEP
  }

  push(t,wifi,ble) {
    if (!Number.isFinite(t) || (this.#time !== null && t <= this.#time))
      throw new RangeError('Expected strictly increasing finite seconds')
    if (typeof wifi !== 'boolean' || typeof ble !== 'boolean')
      throw new TypeError('Expected Boolean Wi-Fi and BLE receipts')
    if (this.#time !== null && Math.abs(t-this.#time-STEP) > 1e-6) this.#clear()
    this.#time = t

    const pulse = Number(wifi || ble)
    const slot = this.#cursor
    this.#recent += pulse - this.#pulses[(slot+LONG-SHORT)%LONG]
    this.#count += pulse - this.#pulses[slot]
    this.#pulses[slot] = pulse
    this.#cursor = (slot+1)%LONG
    this.#age = pulse ? 0 : Math.min(LONG*STEP,this.#age+STEP)

    const trust = Math.max(clip(1-this.#age/5),
      clip((this.#count-1)/3) * clip((20-this.#age)/10))
    const scale = this.#warmup < SHORT ? 0 : 1-trust
    if (this.#warmup < SHORT) this.#warmup++
    return {age:this.#age,recent:this.#recent,count:this.#count,trust,scale}
  }
}
