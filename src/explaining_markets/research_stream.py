"""Streaming transport for the same frozen model request; never retain reasoning."""
import asyncio
import json
import os
import sys
from types import SimpleNamespace

from openai import AsyncOpenAI
from explaining_markets import predict
from explaining_markets.research_cloud import run


async def stream_completion(messages, seconds, retries, *, model_name=None, effort=None, token_budget=None):
    async with AsyncOpenAI(api_key=os.environ['DEEPSEEK_API_KEY'],
                           base_url=os.environ.get('DEEPSEEK_BASE_URL', 'https://api.deepseek.com'),
                           timeout=seconds, max_retries=retries) as client:
        async def consume():
            stream = await client.chat.completions.create(
                model=model_name or predict.deepseek_model(), messages=messages,
                response_format={'type': 'json_object'},
                reasoning_effort=effort or os.environ.get('DEEPSEEK_REASONING_EFFORT', 'max'),
                extra_body={'thinking': {'type': 'enabled'}},
                max_tokens=token_budget or int(os.environ.get('DEEPSEEK_MAX_TOKENS', '8192')),
                stream=True, stream_options={'include_usage': True})
            content, usage, finish, served = [], None, None, model_name
            async for chunk in stream:
                served = chunk.model or served
                if chunk.usage is not None:
                    usage = chunk.usage
                if chunk.choices:
                    choice = chunk.choices[0]
                    if choice.delta.content:
                        content.append(choice.delta.content)
                    if choice.finish_reason:
                        finish = choice.finish_reason
            return SimpleNamespace(model=served, usage=usage, choices=[SimpleNamespace(
                finish_reason=finish, message=SimpleNamespace(content=''.join(content)))])
        return await asyncio.wait_for(consume(), timeout=seconds)


if __name__ == '__main__':
    predict._deepseek_completion = stream_completion
    with open(sys.argv[1]) as stream:
        run(json.load(stream))
