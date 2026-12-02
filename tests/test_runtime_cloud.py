from copy import deepcopy

from experiments.runtime.runtime_cloud import assess


def test_valid_linux_metrics_do_not_hide_wrong_weights_gpu_secrets_or_training_imports():
    gates={'maximum_prediction_abs_difference':1e-6}
    result={'observed':{'maximum_prediction_abs_difference':1e-8},'system':'Linux',
        'no_training_library_or_research_imports':True,'provider_or_competition_keys_present':False,
        'cuda_build':None,'case_count':16,'artifact_identity':{'model':True}}
    assert all(assess(result,gates).values())
    for key,value,failed in [('system','Darwin','linux'),('cuda_build','12.8','cpu_only'),
        ('provider_or_competition_keys_present',True,'no_provider_or_competition_keys'),
        ('no_training_library_or_research_imports',False,'no_training_imports'),('case_count',15,'case_count'),
        ('artifact_identity',{'model':False},'artifact_identity')]:
        changed=deepcopy(result);changed[key]=value
        assert not assess(changed,gates)[failed]
