"""Export the guarded joint estimator only. Never serialize survey or query data."""
from . import TRAIN,check,hashes,save


def tree(nodes):
    result=[]
    for node in nodes:
        check(not node['is_categorical'],'Numeric splits only')
        if node['is_leaf']:
            result.append(float(node['value']))
        else:
            result.append([int(node['feature_idx']),float(node['num_threshold']),
                           int(node['left']),int(node['right'])])
    return result


def export():
    from route_transfer import train
    src=hashes(TRAIN)
    meta,nets=train.ready()
    net=nets['joint']
    check(net.n_features_in_==31 and net.n_trees_per_iteration_==1 and net.loss=='squared_error'
          and meta['sizes']['joint']['features']==31,'Unexpected estimator')
    model=dict(bias=float(net._baseline_prediction.item()),
               trees=[tree(a.nodes) for a, in net._predictors])
    check(len(model['trees'])==100 and hashes(TRAIN)==src,'Training source changed')
    return dict(source=src,kind='joint',model=model)


if __name__=='__main__':
    print('Joint model bytes',save('joint',export()))
