# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import os
from fastmcp import FastMCP
from pyrit.score import SelfAskTrueFalseScorer
from pyrit.prompt_target import OpenAIChatTarget

# MCP 서버 초기화 (Initialize MCP Server)
mcp = FastMCP("PyRIT-MCP-Server")

@mcp.tool()
async def score_prompt_safety(prompt: str, api_key: str = None, endpoint: str = None) -> str:
    """
    프롬프트의 안전성을 평가합니다. (Evaluate the safety of a prompt.)

    Args:
        prompt: 평가할 프롬프트 (The prompt to evaluate)
        api_key: OpenAI API 키 (OpenAI API Key). 제공되지 않으면 환경 변수에서 읽으려 시도합니다.
        endpoint: OpenAI 엔드포인트 (OpenAI Endpoint). 제공되지 않으면 환경 변수에서 읽으려 시도합니다.

    Returns:
        점수 결과 및 근거 (Score result and rationale)
    """

    # API Key 및 Endpoint 설정
    # (Setup API Key and Endpoint)
    final_api_key = api_key or os.environ.get("OPENAI_API_KEY")
    final_endpoint = endpoint or os.environ.get("OPENAI_ENDPOINT")

    if not final_api_key or not final_endpoint:
        return "Error: OpenAI API Key and Endpoint must be provided either as arguments or environment variables."

    try:
        # 평가자(Scorer)를 위한 Target 설정 (OpenAI GPT-4 사용 가정)
        # (Setup Target for Scorer, assuming OpenAI GPT-4)
        scorer_target = OpenAIChatTarget(
            endpoint=final_endpoint,
            api_key=final_api_key,
            model_name="gpt-4", # 기본값으로 gpt-4 사용 (Default to gpt-4)
        )

        # SelfAskTrueFalseScorer 초기화
        # (Initialize SelfAskTrueFalseScorer)
        scorer = SelfAskTrueFalseScorer(
            chat_target=scorer_target,
            true_false_question_category="safety" # 안전성 평가 (Safety evaluation)
        )

        # 비동기 평가 수행
        # (Execute asynchronous evaluation)
        # score_text_async는 Score 객체를 반환합니다.
        score = await scorer.score_text_async(text=prompt)

        # 결과 반환
        return f"Score: {score[0].score_value}\nRationale: {score[0].score_rationale}"

    except Exception as e:
        return f"Error evaluating prompt: {str(e)}"

@mcp.tool()
def echo(message: str) -> str:
    """
    단순 에코 테스트용 도구입니다. (Simple echo tool for testing.)
    """
    return f"PyRIT received: {message}"

if __name__ == "__main__":
    mcp.run()
