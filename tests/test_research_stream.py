import asyncio
from types import SimpleNamespace as NS

from explaining_markets import research_stream
from explaining_markets import research_unlimited


def test_stream_preserves_content_usage_and_configuration_without_retaining_reasoning(monkeypatch):
    captured={}
    usage=NS(prompt_tokens=30,completion_tokens=40)
    chunks=[NS(model='deepseek-v4-pro',usage=None,choices=[NS(delta=NS(content=None,reasoning_content='private'),finish_reason=None)]),
            NS(model='deepseek-v4-pro',usage=None,choices=[NS(delta=NS(content='{"predicted_percentile":0.6}'),finish_reason='stop')]),
            NS(model='deepseek-v4-pro',usage=usage,choices=[])]
    class Client:
        def __init__(self,**kwargs):self.chat=NS(completions=self)
        async def __aenter__(self):return self
        async def __aexit__(self,*args):pass
        async def create(self,**kwargs):
            captured.update(kwargs)
            async def values():
                for chunk in chunks:yield chunk
            return values()
    monkeypatch.setenv('DEEPSEEK_API_KEY','test')
    monkeypatch.setattr(research_stream,'AsyncOpenAI',Client)
    result=asyncio.run(research_stream.stream_completion([],120,0,model_name='deepseek-v4-pro',effort='max',token_budget=8192))
    assert result.choices[0].message.content=='{"predicted_percentile":0.6}'
    assert 'private' not in repr(result)
    assert result.usage is usage and result.choices[0].finish_reason=='stop'
    assert captured['max_tokens']==8192 and captured['reasoning_effort']=='max'
    assert captured['stream'] and captured['stream_options']=={'include_usage':True}


def test_unlimited_round_uses_provider_maximum_and_no_client_deadline(monkeypatch):
    captured={}
    async def completion(messages,seconds,retries,**kwargs):
        captured.update(seconds=seconds,retries=retries,**kwargs)
        return 'complete'
    monkeypatch.setattr(research_unlimited,'stream_completion',completion)
    result=asyncio.run(research_unlimited.unlimited_completion([],120,0,model_name='deepseek-v4-pro',effort='max',token_budget=8192))
    assert result=='complete'
    assert captured['seconds'] is None and captured['token_budget']==393216
    assert captured['model_name']=='deepseek-v4-pro' and captured['effort']=='max'
