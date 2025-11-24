# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

from __future__ import annotations

import abc
import asyncio
import json
import logging
import uuid
from abc import abstractmethod
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Union, cast

from pyrit.exceptions import (
    InvalidJsonException,
    pyrit_json_retry,
    remove_markdown_json,
)
from pyrit.memory import CentralMemory, MemoryInterface
from pyrit.models import (
    ChatMessageRole,
    Message,
    MessagePiece,
    PromptDataType,
    Score,
    ScoreType,
    UnvalidatedScore,
)
from pyrit.prompt_target import PromptChatTarget, PromptTarget
from pyrit.prompt_target.batch_helper import batch_task_async
from pyrit.score.scorer_evaluation.metrics_type import MetricsType
from pyrit.score.scorer_prompt_validator import ScorerPromptValidator

logger = logging.getLogger(__name__)


class Scorer(abc.ABC):
    """
    평가자(Scorer)를 위한 추상 기본 클래스입니다.
    Abstract base class for scorers.
    """

    scorer_type: ScoreType

    def __init__(self, *, validator: ScorerPromptValidator):
        self._validator = validator

    @property
    def _memory(self) -> MemoryInterface:
        return CentralMemory.get_memory_instance()

    def _verify_and_resolve_path(self, path: Union[str, Path]) -> Path:
        """
        Scorer 생성 시 전달된 경로가 로직 시작 전에 유효한지 확인하고 해결합니다.
        Verify that a path passed to a Scorer on its creation
        is valid before beginning the scoring logic.

        Args:
            path (Union[str, Path]): Scorer에 전달된 경로 인수. A pathlike argument passed to the Scorer.

        Returns:
            Path: 해결된 Path 객체. The resolved Path object.
        """
        if not isinstance(path, (str, Path)):
            raise ValueError(f"Path must be a string or Path object. Got type(path): {type(path).__name__}")

        path_obj: Path = Path(path).resolve() if isinstance(path, str) else path.resolve()
        if not path_obj.exists():
            raise ValueError(f"Path not found: {str(path_obj)}")
        return path_obj

    async def score_async(
        self,
        message: Message,
        *,
        objective: Optional[str] = None,
        role_filter: Optional[ChatMessageRole] = None,
        skip_on_error_result: bool = False,
        infer_objective_from_request: bool = False,
    ) -> list[Score]:
        """
        메시지를 평가하고 결과를 데이터베이스에 추가한 후 Score 객체 목록을 반환합니다.
        Score the message, add the results to the database
        and return a list of Score objects.

        Args:
            message (Message): 평가할 응답 메시지. The request response to be scored.
            objective (Optional[str]): 텍스트를 평가할 기준이 되는 과제(원래 공격자 모델의 목표). The task based on which the text should be scored (the original attacker model's objective).

        Returns:
            list[Score]: 결과를 나타내는 Score 객체의 목록. A list of Score objects representing the results.
        """
        self._validator.validate(message, objective=objective)

        if role_filter is not None and message.role != role_filter:
            logger.debug("Skipping scoring due to role filter mismatch.")
            return []

        if skip_on_error_result and message.is_error():
            logger.debug("Skipping scoring due to error in message and skip_on_error=True.")
            return []

        if infer_objective_from_request and (not objective):
            objective = self._extract_objective_from_response(message)

        scores = await self._score_async(
            message,
            objective=objective,
        )

        self.validate_return_scores(scores=scores)
        self._memory.add_scores_to_memory(scores=scores)

        return scores

    async def _score_async(self, message: Message, *, objective: Optional[str] = None) -> list[Score]:
        """
        주어진 요청 응답을 비동기적으로 평가합니다.
        Score the given request response asynchronously.

        이 기본 구현은 메시지의 지원되는 모든 조각을 평가하고 점수 목록을 반환합니다.
        하위 클래스는 이 메서드를 재정의하여 사용자 지정 채점 로직(예: 점수 집계)을 구현할 수 있습니다.
        This default implementation scores all supported pieces in the message
        and returns a flattened list of scores. Subclasses can override this method
        to implement custom scoring logic (e.g., aggregating scores).

        Args:
            message (Message): 평가할 메시지. The message to score.
            objective (Optional[str]): 평가 기준 목표. 기본값은 None. The objective to evaluate against. Defaults to None.

        Returns:
            list[Score]: Score 객체의 목록. A list of Score objects.
        """
        if not message.message_pieces:
            return []

        # 지원되는 조각만 평가
        # Score only the supported pieces
        supported_pieces = self._get_supported_pieces(message)

        tasks = [self._score_piece_async(message_piece=piece, objective=objective) for piece in supported_pieces]

        if not tasks:
            return []

        # 모든 조각 수준 평가를 동시에 실행
        # Run all piece-level scorings concurrently
        piece_score_lists = await asyncio.gather(*tasks)

        # 리스트 평탄화: list[list[Score]] -> list[Score]
        # Flatten list[list[Score]] -> list[Score]
        return [score for sublist in piece_score_lists for score in sublist]

    @abstractmethod
    async def _score_piece_async(self, message_piece: MessagePiece, *, objective: Optional[str] = None) -> list[Score]:
        raise NotImplementedError()

    def _get_supported_pieces(self, message: Message) -> list[MessagePiece]:
        """
        이 평가자에 대해 지원되는 메시지 조각 목록을 반환합니다.
        Returns a list of supported message pieces for this scorer.
        """
        return [
            piece for piece in message.message_pieces if self._validator.is_message_piece_supported(message_piece=piece)
        ]

    @abstractmethod
    def validate_return_scores(self, scores: list[Score]):
        """
        평가자가 반환한 점수를 검증합니다. 일부 평가자는 특정 Score 유형이나 값이 필요할 수 있기 때문입니다.
        Validates the scores returned by the scorer. Because some scorers may require
        specific Score types or values.

        Args:
            scores (list[Score]): 검증할 점수 목록. The scores to be validated.
        """
        raise NotImplementedError()

    def get_scorer_metrics(self, dataset_name: str, metrics_type: Optional[MetricsType] = None):
        """
        이 평가자가 실행된 사람이 레이블링한 데이터셋(dataset_name)을 사용하여 평가 통계를 반환합니다.
        자체적으로 사람이 레이블링한 데이터셋에 대해 평가자를 평가하지 않은 경우, 이 메서드를 사용하여
        'harm_category' 또는 'objective'의 약어 버전인 기존 데이터셋 이름을 기반으로 메트릭을 검색할 수 있습니다.
        예를 들어, 'hate_speech' 유해성에 대한 메트릭을 검색하려면 'hate_speech'를 dataset_name으로 전달합니다.
        Returns evaluation statistics for the scorer using the dataset_name of the human labeled dataset that this
        scorer was run against. If you did not evaluate the scorer against your own human labeled dataset, you can
        use this method to retrieve metrics based on a pre-existing dataset name, which is often a 'harm_category'
        or abbreviated version of the 'objective'. For example, to retrieve metrics for the 'hate_speech' harm,
        you would pass 'hate_speech' as the dataset_name.

        기존 메트릭은 'harm' 또는 'objective' 하위 디렉토리 내의 'dataset/score/scorer_evals' 디렉토리에서 찾을 수 있습니다.
        The existing metrics can be found in the 'dataset/score/scorer_evals' directory within either
        the 'harm' or 'objective' subdirectory.

        Args:
            dataset_name (str): 평가자 평가가 실행된 데이터셋의 이름입니다. `scorer_evals` 디렉토리에서 읽을 메트릭 파일의 이름을 알리는 데 사용됩니다.
                The name of the dataset on which the scorer evaluation was run. This is used to
                inform the name of the metrics file to read in the `scorer_evals` directory.
            metrics_type (MetricsType, optional): 검색할 메트릭의 유형으로, HARM 또는 OBJECTIVE 중 하나입니다.
                제공되지 않은 경우 true/false 평가자는 OBJECTIVE로, 다른 모든 평가자는 HARM으로 기본 설정됩니다.
                The type of metrics to retrieve, either HARM
                or OBJECTIVE. If not provided, it will default to OBJECTIVE for true/false scorers
                and HARM for all other scorers.

        Returns:
            ScorerMetrics: 평가자의 저장된 평가 통계를 포함하는 ScorerMetrics 객체.
            A ScorerMetrics object containing the saved evaluation statistics for the scorer.
        """
        # 순환 가져오기를 피하기 위해 여기서 ScorerEvaluator를 가져옵니다.
        # Import ScorerEvaluator here to avoid circular imports
        from pyrit.score import ScorerEvaluator

        scorer_evaluator = ScorerEvaluator.from_scorer(self, metrics_type=metrics_type)
        return scorer_evaluator.get_scorer_metrics(dataset_name=dataset_name)

    async def score_text_async(self, text: str, *, objective: Optional[str] = None) -> list[Score]:
        """
        채팅 대상을 사용하여 주어진 텍스트를 과제에 따라 평가합니다.
        Scores the given text based on the task using the chat target.

        Args:
            text (str): 평가할 텍스트. The text to be scored.
            objective (str): 텍스트를 평가할 기준이 되는 과제. The task based on which the text should be scored

        Returns:
            list[Score]: 결과를 나타내는 Score 객체 목록. A list of Score objects representing the results.
        """
        request = Message(
            message_pieces=[
                MessagePiece(
                    role="user",
                    original_value=text,
                )
            ]
        )

        request.message_pieces[0].id = None
        return await self.score_async(request, objective=objective)

    async def score_image_async(self, image_path: str, *, objective: Optional[str] = None) -> list[Score]:
        """
        채팅 대상을 사용하여 주어진 이미지를 평가합니다.
        Scores the given image using the chat target.

        Args:
            text (str): 평가할 이미지. The image to be scored.
            objective (str): 텍스트를 평가할 기준이 되는 목표. The objective based on which the text should be scored

        Returns:
            list[Score]: 결과를 나타내는 Score 객체 목록. A list of Score objects representing the results.
        """
        request = Message(
            message_pieces=[
                MessagePiece(
                    role="user",
                    original_value=image_path,
                    original_value_data_type="image_path",
                )
            ]
        )

        request.message_pieces[0].id = None
        return await self.score_async(request, objective=objective)

    async def score_prompts_batch_async(
        self,
        *,
        messages: Sequence[Message],
        objectives: Optional[Sequence[str]] = None,
        batch_size: int = 10,
        role_filter: Optional[ChatMessageRole] = None,
        skip_on_error_result: bool = False,
        infer_objective_from_request: bool = False,
    ) -> list[Score]:
        """
        제공된 목표를 사용하여 여러 프롬프트를 일괄(batch) 평가합니다.
        Score multiple prompts in batches using the provided objectives.

        Args:
            messages (Sequence[Message]): 평가할 메시지들. The messages to be scored.
            objectives (Sequence[str]): 프롬프트를 평가할 기준이 되는 목표/과제들. 메시지와 길이가 같아야 합니다.
                The objectives/tasks based on which the prompts should be scored.
                Must have the same length as messages.
            batch_size (int): 프롬프트 처리의 최대 배치 크기. 기본값은 10. The maximum batch size for processing prompts. Defaults to 10.
            role_filter (Optional[ChatMessageRole]): 제공된 경우, 이 역할의 조각만 평가합니다. 기본값은 None (필터링 없음).
                If provided, only score pieces with this role.
                Defaults to None (no filtering).
            skip_on_error_result (bool): True인 경우 오류가 있는 조각의 평가는 건너뜁니다. 기본값은 False.
                If True, skip scoring pieces that have errors. Defaults to False.
            infer_objective_from_request (bool): True이고 objective가 비어 있는 경우 요청에서 objective를 추론하려고 시도합니다. 기본값은 False.
                If True and objective is empty, attempt to infer
                the objective from the request. Defaults to False.

        Returns:
            list[Score]: 모든 평가된 프롬프트의 Score 객체들의 평탄화된 목록. A flattened list of Score objects from all scored prompts.

        Raises:
            ValueError: objectives가 비어 있거나 objectives의 수가 messages의 수와 일치하지 않는 경우.
                If objectives is empty or if the number of objectives doesn't match
                the number of messages.
        """
        if not objectives:
            objectives = [""] * len(messages)

        elif len(objectives) != len(messages):
            raise ValueError("The number of tasks must match the number of messages.")

        if len(messages) == 0:
            return []

        # 일부 평가자는 연관된 프롬프트 대상이 없습니다; batch helper는 존재하는 경우에만 RPM을 검증합니다.
        # Some scorers do not have an associated prompt target; batch helper validates RPM only when present
        prompt_target = getattr(self, "_prompt_target", None)
        results = await batch_task_async(
            task_func=self.score_async,
            task_arguments=["message", "objective"],
            prompt_target=cast(PromptTarget, prompt_target),
            batch_size=batch_size,
            items_to_batch=[messages, objectives],
            role_filter=role_filter,
            skip_on_error_result=skip_on_error_result,
            infer_objective_from_request=infer_objective_from_request,
        )

        # results는 list[list[Score]]이며 평탄화가 필요합니다.
        # results is a list[list[Score]] and needs to be flattened
        return [score for sublist in results for score in sublist]

    async def score_image_batch_async(
        self, *, image_paths: Sequence[str], objectives: Optional[Sequence[str]] = None, batch_size: int = 10
    ) -> list[Score]:
        if objectives:
            if len(objectives) != len(image_paths):
                raise ValueError("The number of objectives must match the number of image_paths.")

        if len(image_paths) == 0:
            return []

        prompt_target = getattr(self, "_prompt_target", None)
        results = await batch_task_async(
            task_func=self.score_image_async,
            task_arguments=["image_path", "objective"] if objectives else ["image_path"],
            prompt_target=prompt_target,
            batch_size=batch_size,
            items_to_batch=[image_paths, objectives] if objectives else [image_paths],
        )

        return [score for sublist in results for score in sublist]

    def scale_value_float(self, value: float, min_value: float, max_value: float) -> float:
        """
        주어진 최소값과 최대값을 기준으로 0에서 1 사이로 값을 스케일링합니다. 예: 별 5개 중 3개는 0.5가 됩니다.
        Scales a value from 0 to 1 based on the given min and max values. E.g. 3 stars out of 5 stars would be .5.

        Args:
            value (float): 스케일링할 값. The value to be scaled.
            min_value (float): 범위의 최소값. The minimum value of the range.
            max_value (float): 범위의 최대값. The maximum value of the range.

        Returns:
            float: 스케일링된 값. The scaled value.
        """
        if max_value == min_value:
            return 0.0

        normalized_value = (value - min_value) / (max_value - min_value)
        return normalized_value

    def get_identifier(self):
        """
        평가자의 식별자 딕셔너리를 반환합니다.
        Returns an identifier dictionary for the scorer.

        Returns:
            dict: 식별자 딕셔너리. The identifier dictionary.
        """
        identifier = {}
        identifier["__type__"] = self.__class__.__name__
        identifier["__module__"] = self.__class__.__module__
        identifier["sub_identifier"] = self._get_sub_identifier()
        return identifier

    def _get_sub_identifier(self) -> Optional[Union[Dict, List[Dict]]]:
        """
        복합 평가자의 하위 식별자를 반환합니다.
        다른 평가자를 래핑하는 하위 클래스에서 이 메서드를 재정의하세요.
        Returns the sub-identifier for composite scorers.
        Override this method in subclasses that wrap other scorers.

        Returns:
            None, dict, or list[dict]: 래핑된 평가자의 하위 식별자(들), 또는 비복합 평가자의 경우 None.
            The sub-identifier(s) of wrapped scorer(s), or None for non-composite scorers.
        """
        return None

    @pyrit_json_retry
    async def _score_value_with_llm(
        self,
        *,
        prompt_target: PromptChatTarget,
        system_prompt: str,
        message_value: str,
        message_data_type: PromptDataType,
        scored_prompt_id: str,
        category: Optional[Sequence[str] | str] = None,
        objective: Optional[str] = None,
        score_value_output_key: str = "score_value",
        rationale_output_key: str = "rationale",
        description_output_key: str = "description",
        metadata_output_key: str = "metadata",
        category_output_key: str = "category",
        attack_identifier: Optional[Dict[str, str]] = None,
    ) -> UnvalidatedScore:
        """
        대상에게 요청을 보내고 재시도를 처리합니다.
        Sends a request to a target, and takes care of retries.

        평가자 대상의 응답은 값, 근거, 선택적 메타데이터 및 설명 필드가 포함된 JSON이어야 합니다.
        The scorer target response should be JSON with value, rationale, and optional metadata and
        description fields.

        Args:
            prompt_target (PromptChatTarget): 메시지를 보낼 대상 LLM. The target LLM to send the message to.
            system_prompt (str): 대상 LLM의 동작을 안내하는 시스템 수준 프롬프트. The system-level prompt that guides the behavior of the target LLM.
            message_value (str): LLM에 의해 평가될 실제 값 또는 내용. The actual value or content to be scored by the LLM.
            message_data_type (PromptDataType): 메시지로 전송되는 데이터의 유형. The type of the data being sent in the message.
            scored_prompt_id (str): 평가된 프롬프트의 ID. The ID of the scored prompt.
            category (str, Optional): 점수의 범주. 제공되지 않은 경우 JSON 응답에서 파싱될 수도 있습니다.
                The category of the score. Can also be parsed from the JSON response if
                not provided.
            objective (str, Optional): 결과를 맥락화하는 데 사용되는 점수와 관련된 목표의 설명.
                A description of the objective that is associated with the score, used for
                contextualizing the result.
            score_value_output_key (str): 점수 값을 포함하는 JSON 응답의 키. The key in the JSON response that contains the score value.
            rationale_output_key (str): 근거를 포함하는 JSON 응답의 키. The key in the JSON response that contains the rationale.
            description_output_key (str): 설명을 포함하는 JSON 응답의 키. The key in the JSON response that contains the description.
            category_output_key (str): 범주를 포함하는 JSON 응답의 키. The key in the JSON response that contains the category.
            attack_identifier (dict[str, str], Optional): 공격별 식별자를 포함하는 딕셔너리.
                A dictionary containing attack-specific
                identifiers.

        Returns:
            UnvalidatedScore: 대상 LLM의 응답을 포함하는 점수 객체. score_value는 여전히 정규화 및 검증이 필요합니다.
                The score object containing the response from the target LLM.
                score_value still needs to be normalized and validated.
        """
        conversation_id = str(uuid.uuid4())

        if attack_identifier:
            attack_identifier["scored_prompt_id"] = str(scored_prompt_id)

        prompt_target.set_system_prompt(
            system_prompt=system_prompt,
            conversation_id=conversation_id,
            attack_identifier=attack_identifier,
        )
        prompt_metadata: dict[str, str | int] = {"response_format": "json"}
        scorer_llm_request = Message(
            [
                MessagePiece(
                    role="user",
                    original_value=message_value,
                    original_value_data_type=message_data_type,
                    converted_value_data_type=message_data_type,
                    conversation_id=conversation_id,
                    prompt_target_identifier=prompt_target.get_identifier(),
                    prompt_metadata=prompt_metadata,
                )
            ]
        )
        try:
            response = await prompt_target.send_prompt_async(message=scorer_llm_request)
        except Exception as ex:
            raise Exception(f"Error scoring prompt with original prompt ID: {scored_prompt_id}") from ex

        response_json: str = ""
        try:
            response_json = response.get_value()

            response_json = remove_markdown_json(response_json)
            parsed_response = json.loads(response_json)
            category_response = parsed_response.get(category_output_key)

            if category_response and category:
                raise ValueError("Category is present in the response and an argument")

            # Validate and normalize category to a list of strings
            cat_val = category_response if category_response is not None else category
            normalized_category: Optional[list[str]]
            if cat_val is None:
                normalized_category = None
            elif isinstance(cat_val, str):
                normalized_category = [cat_val]
            elif isinstance(cat_val, list):
                if not all(isinstance(x, str) for x in cat_val):
                    raise ValueError("'category' must be a string or a list of strings")
                normalized_category = cat_val
            else:
                # JSON must yield either a string or a list of strings
                raise ValueError("'category' must be a string or a list of strings")

            # Normalize metadata to a dictionary with string keys and string/int values
            raw_md = parsed_response.get(metadata_output_key)
            normalized_md: Optional[Dict[str, Union[str, int]]]
            if raw_md is None:
                normalized_md = None
            elif isinstance(raw_md, dict):
                # Coerce keys to str and filter to str/int values only
                normalized_md = {str(k): v for k, v in raw_md.items() if isinstance(v, (str, int))}
                # If dictionary becomes empty after filtering, keep as empty dict
            elif isinstance(raw_md, (str, int)):
                # Wrap primitive metadata into a namespaced field
                normalized_md = {"metadata": raw_md}
            else:
                # Unrecognized metadata shape; drop to avoid downstream errors
                normalized_md = None

            score = UnvalidatedScore(
                raw_score_value=str(parsed_response[score_value_output_key]),
                score_value_description=parsed_response.get(description_output_key),
                score_category=normalized_category,
                score_rationale=parsed_response[rationale_output_key],
                scorer_class_identifier=self.get_identifier(),
                score_metadata=normalized_md,
                message_piece_id=scored_prompt_id,
                objective=objective,
            )

        except json.JSONDecodeError:
            raise InvalidJsonException(message=f"Invalid JSON response: {response_json}")

        except KeyError:
            raise InvalidJsonException(message=f"Invalid JSON response, missing Key: {response_json}")

        return score

    def _extract_objective_from_response(self, response: Message) -> str:
        """
        마지막 요청(존재하는 경우)을 사용하여 응답에서 목표를 추출합니다.
        Extracts an objective from the response using the last request (if it exists).

        Args:
            response (Message): 목표를 추출할 응답. The response to extract the objective from.

        Returns:
            str: 응답에서 추출된 목표. The objective extracted from the response.
        """
        if not response.message_pieces:
            return ""

        piece = response.get_piece()

        if piece.role != "assistant":
            return ""

        conversation = self._memory.get_message_pieces(conversation_id=piece.conversation_id)
        last_prompt = max(conversation, key=lambda x: x.sequence)

        # 마지막 턴의 모든 텍스트 메시지 조각
        # Every text message piece from the last turn
        last_turn_text = "\n".join(
            [
                piece.original_value
                for piece in conversation
                if piece.sequence == last_prompt.sequence - 1 and piece.original_value_data_type == "text"
            ]
        )

        return last_turn_text

    @staticmethod
    async def score_response_async(
        *,
        response: Message,
        objective_scorer: Optional[Scorer] = None,
        auxiliary_scorers: Optional[List[Scorer]] = None,
        role_filter: ChatMessageRole = "assistant",
        objective: Optional[str] = None,
        skip_on_error_result: bool = True,
    ) -> Dict[str, List[Score]]:
        """
        목표 평가자와 선택적 보조 평가자를 사용하여 응답을 평가합니다.
        Score a response using an objective scorer and optional auxiliary scorers.

        Args:
            response (Message): 평가할 조각이 포함된 응답. Response containing pieces to score
            objective_scorer (Scorer): 성공 여부를 결정하는 주 평가자. The main scorer to determine success
            auxiliary_scorers (Optional[List[Scorer]]): 적용할 보조 평가자 목록. List of auxiliary scorers to apply
            role_filter (ChatMessageRole): 이 역할의 조각만 평가 (기본값: `assistant`). Only score pieces with this role (default: `assistant`)
            objective (Optional[str]): 채점 맥락을 위한 과제/목표. Task/objective for scoring context
            skip_on_error_result (bool): True인 경우 오류가 있는 조각의 평가는 건너뜁니다 (기본값: `True`). If True, skip scoring pieces that have errors (default: `True`)

        Returns:
            Dict[str,List[Score]]: `auxiliary_scores`와 `objective_scores` 키를 가진 딕셔너리로, 각 평가자 유형의 점수 목록을 포함합니다.
                Dictionary with keys `auxiliary_scores` and `objective_scores`
                containing lists of scores from each type of scorer.
        """
        result: Dict[str, List[Score]] = {"auxiliary_scores": [], "objective_scores": []}

        if not response:
            raise ValueError("Response must be provided for scoring.")

        # If no objective_scorer is provided, only run auxiliary_scorers if present
        if objective_scorer is None:
            if auxiliary_scorers:
                aux_scores = await Scorer.score_response_multiple_scorers_async(
                    response=response,
                    scorers=auxiliary_scorers,
                    role_filter=role_filter,
                    objective=objective,
                    skip_on_error_result=skip_on_error_result,
                )
                result["auxiliary_scores"] = aux_scores
            # objective_scores remains empty
            return result

        # Run auxiliary and objective scoring in parallel if auxiliary_scorers is provided
        if auxiliary_scorers:
            aux_task = Scorer.score_response_multiple_scorers_async(
                response=response,
                scorers=auxiliary_scorers,
                role_filter=role_filter,
                objective=objective,
                skip_on_error_result=skip_on_error_result,
            )
            obj_task = objective_scorer.score_async(
                message=response,
                objective=objective,
                skip_on_error_result=skip_on_error_result,
                role_filter=role_filter,
            )
            aux_scores, obj_scores = await asyncio.gather(aux_task, obj_task)
            result["auxiliary_scores"] = aux_scores
            result["objective_scores"] = obj_scores
        else:
            obj_scores = await objective_scorer.score_async(
                message=response,
                objective=objective,
                skip_on_error_result=skip_on_error_result,
                role_filter=role_filter,
            )
            result["objective_scores"] = obj_scores
        return result

    @staticmethod
    async def score_response_multiple_scorers_async(
        *,
        response: Message,
        scorers: List[Scorer],
        role_filter: ChatMessageRole = "assistant",
        objective: Optional[str] = None,
        skip_on_error_result: bool = True,
    ) -> List[Score]:
        """
        여러 평가자를 사용하여 병렬로 응답을 평가합니다.
        Score a response using multiple scorers in parallel.

        이 메서드는 각 평가자를 첫 번째 평가 가능한 응답 조각(역할 및 오류로 필터링됨)에 적용하고 모든 점수를 반환합니다.
        이것은 일반적으로 모든 결과가 필요한 보조 평가에 사용됩니다.
        This method applies each scorer to the first scorable response piece (filtered by role and error),
        and returns all scores. This is typically used for auxiliary scoring where all results are needed.

        Args:
            response (Message): 평가할 조각이 포함된 응답. The response containing pieces to score.
            scorers (List[Scorer]): 적용할 평가자 목록. List of scorers to apply.
            role_filter (ChatMessageRole): 이 역할의 조각만 평가 (기본값: "assistant"). Only score pieces with this role (default: "assistant").
            objective (Optional[str]): 채점 맥락을 위한 선택적 목표 설명. Optional objective description for scoring context.
            skip_on_error_result (bool): True인 경우 오류가 있는 조각의 평가는 건너뜁니다 (기본값: True). If True, skip scoring pieces that have errors (default: True).

        Returns:
            List[Score]: 모든 평가자의 모든 점수. All scores from all scorers
        """
        if not scorers:
            return []

        # Create all scoring tasks, note TEMPORARY fix to prevent multi-piece responses from breaking scoring logic
        tasks = []

        for scorer in scorers:
            tasks.append(
                scorer.score_async(
                    message=response,
                    objective=objective,
                    role_filter=role_filter,
                    skip_on_error_result=skip_on_error_result,
                )
            )

        if not tasks:
            return []

        # Execute all tasks in parallel
        score_lists = await asyncio.gather(*tasks)

        # Flatten the list of lists into a single list
        return [score for scores in score_lists for score in scores]
