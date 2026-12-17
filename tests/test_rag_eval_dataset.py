"""
检索评测集守卫测试 —— 防"标注漂移"

背景：README 更新了测试数量（481 → 494），但评测集里 gd_07 的 expected_keywords
还写着旧数字 "481"，导致所有策略在 gd_07 上必然 miss、通用文档指标被悄悄少算。
本文件在 CI 里静态校验：
  1. 每条正例的 expected_source 必须是评测语料之一；
  2. 每条正例的 expected_keywords 必须真的出现在对应语料文件里（大小写不敏感）；
  3. 反例必须 expected_empty=True 且不带来源/关键词；
  4. id 唯一、分组数量符合约定（150 条）。
语料文件改了、评测集忘改，CI 直接红灯。
"""

from pathlib import Path

from rag_eval_dataset import CASES, CORPUS_FILES

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class TestRetrievalEvalDatasetIntegrity:
    def test_expected_keywords_exist_in_source_corpus(self):
        texts = {
            src: (PROJECT_ROOT / src).read_text(encoding="utf-8").lower() for src in CORPUS_FILES
        }
        problems = []
        for case in CASES:
            if case["expect_empty"]:
                continue
            source = case["expected_source"]
            if source not in texts:
                problems.append(f"{case['id']}: 未知语料来源 {source!r}")
                continue
            if not case["expected_keywords"]:
                problems.append(f"{case['id']}: 正例缺少 expected_keywords")
                continue
            for kw in case["expected_keywords"]:
                if kw.lower() not in texts[source]:
                    problems.append(f"{case['id']}: 关键词 {kw!r} 不存在于 {source}")
        assert problems == [], "评测集标注漂移（请同步语料或修改标签）：\n" + "\n".join(problems)

    def test_negative_cases_are_well_formed(self):
        for case in CASES:
            if case["expect_empty"]:
                assert case["expected_source"] == ""
                assert case["expected_keywords"] == []
                assert case["category"] == "negative"
            else:
                assert case["expected_source"] in CORPUS_FILES
                assert case["expected_keywords"]

    def test_ids_unique_and_groups_complete(self):
        from collections import Counter

        ids = [case["id"] for case in CASES]
        assert len(ids) == len(set(ids)) == 150
        cats = Counter(case["category"] for case in CASES)
        assert cats == {"fraud_price": 90, "general_docs": 40, "negative": 20}
        subs = Counter(case["subcategory"] for case in CASES)
        assert subs["direct"] == 30
        assert subs["paraphrase"] == 30
        assert subs["attribute"] == 30
        assert subs["domain_out"] == 10
        assert subs["hard_negative"] == 10
