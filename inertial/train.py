"""Train once on building-disjoint raw sensor sequences. No validation or scoring here."""
import os
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS","0")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL","2")
os.environ.setdefault("TF_NUM_INTRAOP_THREADS","3")
os.environ.setdefault("TF_NUM_INTEROP_THREADS","1")
from time import perf_counter
import json
import numpy as np
import tensorflow as tf
from .data import SEED, HERE, WIDTH, sha, check
from .config import CHANNELS, GYRO, PRESS, normalize, EPOCHS

keras = tf.keras

class Walker(keras.Model):
    def __init__(self):
        super().__init__()
        conv = keras.layers.Conv1D
        self.raw1 = conv(12,5,strides=2,activation="relu")
        self.raw2 = conv(16,3,strides=2,activation="relu")
        self.short = conv(32,3,activation="relu",padding="causal")
        self.longer = conv(24,3,dilation_rate=2,activation="relu",padding="causal")
        self.memory = keras.layers.GRU(32,return_sequences=True,reset_after=True)
        self.readout = keras.layers.Dense(2,kernel_initializer=keras.initializers.RandomNormal(stddev=.025),
                            bias_initializer=keras.initializers.Constant([-.52,0.]))
    def call(self, x):
        u = tf.reshape(x[:,:,:WIDTH],[-1,25,6])
        waves = tf.reduce_mean(self.raw2(self.raw1(u)),axis=1)
        shape = tf.shape(x)
        f = tf.concat([tf.reshape(waves,[shape[0],shape[1],16]), x[:,:,WIDTH:]],-1)
        y = self.readout(self.memory(self.longer(self.short(f))))
        return tf.stack([3.*tf.sigmoid(y[:,:,0]),.55*tf.tanh(y[:,:,1])],axis=-1)

def criterion(pred,dirs,target):
    speed,theta = pred[:,:,0],pred[:,:,1]
    c,s = tf.cos(theta),tf.sin(theta)
    local = tf.stack([c*dirs[:,:,0]-s*dirs[:,:,1],s*dirs[:,:,0]+c*dirs[:,:,1]],axis=-1)
    absolute = tf.stack([c*dirs[:,:,2]-s*dirs[:,:,3],s*dirs[:,:,2]+c*dirs[:,:,3]],axis=-1)
    v = .5*speed
    local = tf.reduce_sum(local*(v*dirs[:,:,4])[:,:,None],axis=1)
    absolute = tf.reduce_sum(absolute*(v*dirs[:,:,5])[:,:,None],axis=1)
    norm = lambda x: tf.sqrt(1e-7+tf.reduce_sum(x*x,axis=-1))
    length = (norm(local)-norm(target[:,:2]))/target[:,2]
    vector = norm(absolute-target[:,:2])/target[:,2]
    robust = lambda z: tf.sqrt(.17**2+z*z)-.17
    bias = tf.reduce_sum(theta**2*dirs[:,:,4],axis=1)/tf.reduce_sum(dirs[:,:,4],axis=1)
    return tf.reduce_mean(target[:,3]*(robust(length)+.22*robust(vector)+.055*bias))

def fit(pack, output, epochs=30):
    keras.utils.set_random_seed(SEED)
    tf.config.experimental.enable_op_determinism()
    rng = np.random.default_rng(SEED)
    with np.load(pack) as d:
        check(str(d['source'])==sha(HERE/'data.py'),'Rebuild training pack')
        rows,ix,targets = (d[k] for k in ('rows','offsets','targets'))
        mu,sd = d['mean'],d['std']
        info = json.loads(str(d['info']))
    rows[:,:CHANNELS] = normalize(rows[:,:CHANNELS],mu,sd)
    sites = targets[:,3].copy()
    for site in np.unique(sites):
        targets[sites==site,3] = len(sites)/(3*sum(sites==site))
    model = Walker()
    model(tf.zeros((1,4,CHANNELS)))
    opt = keras.optimizers.Adam(learning_rate=.002,global_clipnorm=1.)
    opt.build(model.trainable_weights)
    @tf.function(input_signature=[tf.TensorSpec([None,None,CHANNELS+6],tf.float32),
                                  tf.TensorSpec([None,4],tf.float32)])
    def train_step(batch,y):
        with tf.GradientTape() as tape:
            pred = model(batch[:,:,:CHANNELS])
            loss = criterion(pred,batch[:,:,CHANNELS:],y)
        grad = tape.gradient(loss,model.trainable_weights)
        opt.apply_gradients(zip(grad,model.trainable_weights))
        return loss
    sizes = np.diff(ix)
    groups = np.searchsorted([24,40,56,80,112,152],sizes)
    curve = []
    print('parameters',model.count_params(),info,flush=True)
    for epoch in range(1,epochs+1):
        started = perf_counter()
        if epoch in [16,24]:
            opt.learning_rate.assign(float(opt.learning_rate.numpy())*.45)
        batches = []
        for g in np.unique(groups):
            ids = rng.permutation(np.flatnonzero(groups==g))
            batches.extend(ids[k:k+64] for k in range(0,len(ids),64))
        rng.shuffle(batches)
        total = 0.
        for ids in batches:
            batch = np.zeros((len(ids),max(sizes[ids]),rows.shape[1]),'f')
            for j,i in enumerate(ids):
                batch[j,:sizes[i]] = rows[ix[i]:ix[i+1]]
                if rng.random()<.25:
                    batch[j,:,GYRO] = 0.
                if rng.random()<.20:
                    batch[j,:,PRESS] = 0.
            err = float(train_step(batch,targets[ids]).numpy())
            check(np.isfinite(err),'Divergence')
            total += err*len(ids)
        curve.append(total/len(sites))
        print('epoch',epoch,round(curve[-1],6),'seconds',round(perf_counter()-started,2),flush=True)
        if epoch in EPOCHS or epoch==epochs:
            weights = {f'w{i}':a for i,a in enumerate(model.get_weights())}
            # A fixed window for checking numerical equivalence of the portable implementation.
            test = rows[:128,:CHANNELS]
            out = model(test[None]).numpy()[0]
            np.savez_compressed(output/f'epoch-{epoch}.npz',mean=mu,std=sd,**weights)
            np.savez(output/f'keras-check-{epoch}.npz',x=test,y=out)
    info.update(loss=curve,seed=SEED,epochs=epochs,parameters=int(model.count_params()),
                versions=dict(tf=tf.__version__,keras=keras.__version__,numpy=np.__version__),
                training_hash=sha(pack),
                sources={f:sha(HERE/f) for f in ['config.py','data.py','train.py','pack.py']})
    (output/'training.json').write_text(json.dumps(info,indent=2),encoding='utf8')

if __name__=='__main__':
    import argparse
    from pathlib import Path
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("pack", type=Path)
    cli.add_argument("out", type=Path)
    cli.add_argument("--epochs", type=int, default=30, choices=range(1,31))
    args = cli.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    fit(args.pack, args.out, args.epochs)
