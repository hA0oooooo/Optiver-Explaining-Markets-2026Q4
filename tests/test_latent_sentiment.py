import numpy as np
from scipy.sparse import csr_matrix

from experiments.text.latent_sentiment_research import pool_facts,matrix


def test_context_pooling_is_equal_fact_and_keeps_empty_documents_zero():
    sums=np.array([[2.,0.],[0.,1.],[0.,4.]])
    vectors=pool_facts(sums,np.array([2.,1.,4.]),[0,2,3,3])
    np.testing.assert_allclose(vectors,[[2**-.5,2**-.5],[0,1],[0,0]])


def test_context_blocks_cannot_silently_replace_the_existing_sentiment_features():
    word=csr_matrix([[1.,2.]])
    p=np.array([[.3,.4,.3]]);context=np.array([[.6,.8]])
    np.testing.assert_array_equal(matrix(word,p,context,'word+sentiment+context').toarray(),[[1,2,.3,.4,.3,.6,.8]])
    np.testing.assert_array_equal(matrix(word,p,context,'sentiment+context').toarray(),[[.3,.4,.3,.6,.8]])
