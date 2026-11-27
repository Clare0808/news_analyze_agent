import os
import json
from pathlib import Path
import unittest
from unittest.mock import patch

from analyze_agent import agent_workflow as workflow
from analyze_agent.news_evidence import group_events
from analyze_agent.news_retriever import search_news


class FakeEmbedding:
    def tolist(self):
        return [0.1, 0.2]


class FakeModel:
    def encode(self, text, normalize_embeddings=False):
        return FakeEmbedding()


class FakeCollection:
    def count(self):
        return 1

    def query(self, **kwargs):
        self.params = kwargs
        return {
            "ids": [["news-1"]],
            "documents": [["颱風造成多處房屋受損，相關機關正在調查災情與後續處理方式。" * 2]],
            "metadatas": [[{"header": "颱風災情", "source": "中央社",
                            "create_time": "2026-11-16 12:00:00",
                            "url": "https://example.com/news-1", "category": "社會"}]],
            "distances": [[0.1]],
        }


class AgentTests(unittest.TestCase):
    def test_core_event_is_independent_from_general_sufficiency(self):
        question = "台灣中央銀行升息對台灣壽險業有何影響？"
        def article(text, key="n1"):
            return {"id": key, "title": "新聞", "source": "中央社", "date": "2026-11-16",
                    "url": "https://example.com/" + key, "content": text}
        cases = [
            ("台灣中央銀行宣布升息一碼。", "confirmed", "occurred"),
            ("台灣中央銀行預期升息一碼。", "unverified", "forecast"),
            ("央行若進一步升息，銀行利差將擴大。", "unverified", "conditional"),
            ("央行補充，雖然沒有升息，市場利率仍上升。", "contradicted", "negated"),
            ("央行宣布降息而非升息。", "contradicted", "opposite"),
            ("美國10年期公債殖利率上升，台灣央行升息仍不明朗。", "unverified", "forecast"),
            ("美國中央銀行宣布升息，台灣壽險業關注債市。", "unverified", "other_subject"),
        ]
        for text, status, kind in cases:
            with self.subTest(text=text):
                result = workflow.assess_core_event(question, [article(text)])
                self.assertEqual(result["evidence_status"], status)
                self.assertEqual(result["evidence"][0]["event_type"], kind)
                item = result["evidence"][0]
                self.assertEqual(text[item["start_offset"]:item["end_offset"]], item["quote"])
        self.assertEqual(workflow.assess_core_event("若台灣中央銀行升息會如何？", [
            article("台灣中央銀行宣布升息一碼。")])["evidence_status"], "not_required")

    def test_ret01_saved_sources_do_not_confirm_event(self):
        path = Path(__file__).resolve().parent.parent / "evaluation" / "results" / "RET-01" / "retrieved_news.json"
        if not path.exists():
            self.skipTest("RET-01 saved corpus not present")
        rounds = json.loads(path.read_text(encoding="utf-8"))
        question = "台灣中央銀行升息對台灣壽險業可能產生哪些影響？"
        event = workflow.assess_core_event(question, rounds[0]["news"])
        self.assertNotEqual(event["evidence_status"], "confirmed")
        self.assertEqual(event["supporting_news_ids"], [])

    def test_core_event_after_analysis_requires_eligible_article(self):
        question = "台灣中央銀行升息對台灣壽險業有何影響？"
        news = [{"id": "n1", "content": "台灣中央銀行宣布升息一碼。"}]
        self.assertEqual(workflow.assess_core_event(question, news)["evidence_status"], "confirmed")
        self.assertEqual(workflow.assess_core_event(question, news, eligible_ids=set())[
            "evidence_status"], "unverified")

    def test_run_agent_event_gap_reuses_search_without_synthesis(self):
        query = "台灣中央銀行升息對台灣壽險業有何影響？"
        news = {"id": "n1", "title": "壽險與利率", "source": "中央社", "date": "2026-11-16",
                "url": "https://example.com/n1", "content": "央行若進一步升息，銀行利差可能擴大。"}
        assessment = {"status": "partially_sufficient", "sufficient": True,
                      "reason": "有一般背景", "missing_information": [],
                      "suggested_search_query": "", "suggested_categories": {}}
        with (patch.object(workflow, "initialize_database", return_value=(None, FakeCollection())),
              patch.object(workflow, "initialize_model", return_value=FakeModel()),
              patch.object(workflow, "search_news", side_effect=[[news], [], []]) as search,
              patch.object(workflow, "assess_data_sufficiency", return_value=assessment),
              patch.object(workflow, "get_crawl_categories") as crawl,
              patch.object(workflow, "analyze_news") as analyze,
              patch.object(workflow, "synthesize_news_analysis") as synthesize):
            report = workflow.run_agent(query)
        self.assertEqual(report["status"], "insufficient_data")
        self.assertEqual(report["assessment"]["status"], "partially_sufficient")
        self.assertTrue(report["core_event"]["required"])
        self.assertEqual(report["core_event"]["evidence_status"], "unverified")
        self.assertEqual(search.call_count, 3)
        crawl.assert_not_called()
        analyze.assert_not_called()
        synthesize.assert_not_called()

    def test_run_agent_rechecks_event_after_failed_article_analysis(self):
        query = "台灣中央銀行升息對台灣壽險業有何影響？"
        news = {"id": "n1", "title": "央行升息", "source": "中央社", "date": "2026-11-16",
                "url": "https://example.com/n1", "content": "台灣中央銀行宣布升息一碼。"}
        assessment = {"status": "sufficient", "sufficient": True, "reason": "足夠",
                      "missing_information": [], "suggested_categories": {}, "suggested_search_query": ""}
        with (patch.object(workflow, "initialize_database", return_value=(None, FakeCollection())),
              patch.object(workflow, "initialize_model", return_value=FakeModel()),
              patch.object(workflow, "search_news", return_value=[news]),
              patch.object(workflow, "assess_data_sufficiency", return_value=assessment),
              patch.object(workflow, "analyze_news", side_effect=ValueError("引文無法核對")),
              patch.object(workflow, "synthesize_news_analysis") as synthesize):
            report = workflow.run_agent(query)
        self.assertEqual(report["status"], "insufficient_data")
        self.assertEqual(report["core_event"]["evidence_status"], "unverified")
        self.assertEqual(len(report["failed_news"]), 1)
        self.assertIsNone(report["synthesis_result"])
        synthesize.assert_not_called()

    def test_hypothetical_question_with_only_background_returns_bounded_mechanisms(self):
        query = "如果台灣中央銀行未來升息，可能對台灣壽險業造成哪些影響？請分別說明既有債券與新投資收益。"
        news = {"id": "n1", "title": "央行利率討論", "source": "中央社", "date": "2026-11-16",
                "url": "https://example.com/n1", "content": "央行理事主張升息，利率維持不變。"}
        assessment = {"status": "partially_sufficient", "sufficient": True, "reason": "背景可分析",
                      "missing_information": ["缺乏壽險投資部位"], "suggested_categories": {},
                      "suggested_search_query": ""}
        analysis = {"relevance": "背景資訊", "verified_evidence": [
            {"news_id": "n1", "quote": "利率維持不變", "evidence_id": "e1", "start": 8, "end": 14}],
            "inferences": [{"inference": "可能有影響", "basis": "模型推論", "confidence": "中"}]}
        with (patch.object(workflow, "initialize_database", return_value=(None, FakeCollection())),
              patch.object(workflow, "initialize_model", return_value=FakeModel()),
              patch.object(workflow, "search_news", return_value=[news]),
              patch.object(workflow, "assess_data_sufficiency", return_value=assessment),
              patch.object(workflow, "analyze_news", return_value=analysis),
              patch.object(workflow, "hypothetical_rate_mechanisms",
                           wraps=workflow.hypothetical_rate_mechanisms) as mechanisms,
              patch.object(workflow, "synthesize_news_analysis") as synthesize):
            report = workflow.run_agent(query)
        self.assertEqual(report["status"], "limited_mechanism_answer")
        self.assertEqual(report["stage"], "post_analysis_gate")
        self.assertEqual(report["reason_code"], "general_mechanism_only")
        self.assertFalse(report["synthesis_executed"])
        self.assertEqual(report["assessment"]["core_event"]["evidence_status"], "not_required")
        self.assertEqual(report["can_answer"], [])
        self.assertIsNone(report["synthesis_result"])
        self.assertEqual(report["news_supported_facts"], [])
        self.assertEqual(len(report["conditional_mechanisms"]), 2)
        self.assertIn("缺乏壽險投資部位", report["cannot_answer"])
        for mechanism in report["conditional_mechanisms"]:
            self.assertEqual(mechanism["news_support"], "none")
            self.assertIn("非本次新聞證實", mechanism["knowledge_source"])
            self.assertTrue(mechanism["conditions"] and mechanism["limitations"])
            self.assertNotIn("模型推論", str(mechanism))
        mechanisms.assert_called_once_with(query, report["assessment"], product=None)
        synthesize.assert_not_called()

    def test_zero_successful_articles_only_eligible_hypothesis_gets_mechanisms(self):
        hypothetical = "如果台灣中央銀行未來升息，可能對台灣壽險業造成哪些影響？請分別說明既有債券與新投資收益。"
        cases = (
            ("hypothetical", hypothetical, "limited_mechanism_answer",
             "general_mechanism_only_no_successful_analysis", 2),
            ("actual_event", "台灣中央銀行升息對台灣壽險業既有債券與新投資收益有何影響？",
             "insufficient_data", "core_event_unverified_after_analysis", 0),
            ("company_results", hypothetical + "請說明富邦人壽的實際損益。",
             "analysis_failed", "no_successful_analysis", 0),
            ("non_hypothetical", "壽險業既有債券與新投資收益受到什麼影響？",
             "analysis_failed", "no_successful_analysis", 0),
        )
        for name, question, status, reason_code, count in cases:
            with self.subTest(name=name):
                news = {"id": "n1", "title": "利率相關新聞", "source": "中央社",
                        "date": "2026-11-16", "url": "https://example.com/n1",
                        "content": "台灣中央銀行宣布升息一碼。"}
                assessment = {"status": "partially_sufficient", "sufficient": True,
                              "missing_information": ["缺乏投資組合資料"],
                              "suggested_categories": {}, "suggested_search_query": ""}
                with (patch.object(workflow, "initialize_database", return_value=(None, FakeCollection())),
                      patch.object(workflow, "initialize_model", return_value=FakeModel()),
                      patch.object(workflow, "search_news", return_value=[news]),
                      patch.object(workflow, "assess_data_sufficiency", return_value=assessment),
                      patch.object(workflow, "analyze_news", side_effect=ValueError("引文無法核對")) as analyze,
                      patch.object(workflow, "hypothetical_rate_mechanisms",
                                   wraps=workflow.hypothetical_rate_mechanisms) as mechanisms,
                      patch.object(workflow, "synthesize_news_analysis") as synthesize):
                    report = workflow.run_agent(question)
                self.assertEqual(report["status"], status)
                self.assertEqual(report["reason_code"], reason_code)
                self.assertEqual(report["stage"], "post_analysis_gate")
                self.assertFalse(report["synthesis_executed"])
                self.assertEqual(report["analysis_results"], [])
                self.assertEqual(report["failed_news"], [{"news_id": "n1", "reason": "引文無法核對"}])
                self.assertEqual(report["can_answer"], [])
                self.assertEqual(report["news_supported_facts"], [])
                self.assertIsNone(report["synthesis_result"])
                self.assertEqual(len(report["conditional_mechanisms"]), count)
                self.assertIn("缺乏投資組合資料", report["cannot_answer"])
                analyze.assert_called_once()
                synthesize.assert_not_called()
                if name == "actual_event":
                    mechanisms.assert_not_called()  # Existing event-evidence gate wins.
                else:
                    mechanisms.assert_called_once_with(question, report["assessment"], product=None)
                if count:
                    self.assertIn("沒有成功的新聞分析", report["reason"])
                    self.assertIn("一般金融原理", report["reason"])
                    self.assertIn("所有新聞分析均未通過核對", report["cannot_answer"][-1])
                    self.assertTrue(all(item["news_support"] == "none" and
                                        item["conditions"] and item["limitations"] and
                                        "非本次新聞證實" in item["knowledge_source"]
                                        for item in report["conditional_mechanisms"]))

    def test_hypothetical_mechanisms_do_not_replace_specific_results_or_event_evidence(self):
        base = "如果台灣中央銀行未來升息，對台灣壽險業既有債券與新投資收益有何影響？"
        assessment = {"core_event": {"required": False, "evidence_status": "not_required"}}
        for query in (base + "請說明實際損益。", base + "請說明國泰人壽公司獲利。",
                      base + "請確認是否已升息。"):
            with self.subTest(query=query):
                self.assertEqual(workflow.hypothetical_rate_mechanisms(query, assessment), [])
        self.assertEqual(workflow.hypothetical_rate_mechanisms(
            base, {"core_event": {"required": True, "evidence_status": "unverified"}}), [])
        self.assertEqual(workflow.hypothetical_rate_mechanisms(
            base, assessment, product={"name": "指定商品", "coverage": ["債券"]}), [])
        self.assertEqual(workflow.hypothetical_rate_mechanisms(
            base + "請分析富邦人壽的結果。", assessment), [])
        self.assertEqual(workflow.hypothetical_rate_mechanisms(
            "台灣中央銀行升息對壽險業既有債券與新投資收益有何影響？", assessment), [])

    def test_no_usable_background_without_hypothesis_stays_insufficient(self):
        assessment = {"status": "sufficient", "sufficient": True, "missing_information": ["沒有產業證據"],
                      "suggested_categories": {}, "suggested_search_query": ""}
        news = {"id": "n1", "title": "宏觀背景", "date": "2026-11-16",
                "url": "https://example.com/n1", "content": "相關背景。"}
        with (patch.object(workflow, "initialize_database", return_value=(None, FakeCollection())),
              patch.object(workflow, "initialize_model", return_value=FakeModel()),
              patch.object(workflow, "search_news", return_value=[news]),
              patch.object(workflow, "assess_data_sufficiency", return_value=assessment),
              patch.object(workflow, "analyze_news", return_value={"relevance": "背景資訊",
                  "verified_evidence": [{"news_id": "n1", "quote": "相關背景。"}]}),
              patch.object(workflow, "synthesize_news_analysis") as synthesize):
            report = workflow.run_agent("壽險業有什麼影響？")
        self.assertEqual(report["status"], "insufficient_data")
        self.assertEqual(report["reason_code"], "no_usable_relevant_evidence")
        self.assertEqual(report["conditional_mechanisms"], [])
        self.assertFalse(report["synthesis_executed"])
        synthesize.assert_not_called()

    def test_search_preserves_source_and_date_filter(self):
        collection = FakeCollection()
        news = search_news("颱風 房屋", FakeModel(), collection,
                           start_date="2026-11-16", end_date="2026-11-16")
        self.assertEqual(len(news), 1)
        self.assertEqual(news[0]["url"], "https://example.com/news-1")
        self.assertEqual(news[0]["source"], "中央社")
        self.assertIn("where", collection.params)

    def test_same_event_is_grouped(self):
        news = group_events([
            {"id": "1", "title": "颱風造成多地住宅受損", "date": "2026-11-16", "url": "same"},
            {"id": "2", "title": "颱風造成多地住宅受損", "date": "2026-11-16", "url": "same"},
        ])
        self.assertEqual(news[0]["event_group_id"], news[1]["event_group_id"])

    def test_insufficient_report_retains_user_context(self):
        product = {"name": "住宅保險", "coverage": ["颱風損失"]}
        assessment = {"status": "insufficient", "reason": "沒有資料",
                      "missing_information": ["缺乏最新新聞"],
                      "suggested_categories": {}, "suggested_search_query": ""}
        with (patch.object(workflow, "initialize_database", return_value=(None, FakeCollection())),
              patch.object(workflow, "initialize_model", return_value=FakeModel()),
              patch.object(workflow, "search_news", return_value=[]),
              patch.object(workflow, "assess_data_sufficiency", return_value=assessment),
              patch.object(workflow, "get_crawl_categories", return_value={})):
            report = workflow.run_agent("颱風有何影響？", product=product,
                                        start_date="2026-11-16", end_date="2026-11-16")
        self.assertEqual(report["status"], "insufficient_data")
        self.assertEqual(report["product"], product)
        self.assertEqual(report["period"], {"start_date": "2026-11-16",
                                            "end_date": "2026-11-16"})

    def test_database_name_uses_configured_value(self):
        from analyze_agent import news_retriever

        self.assertEqual(news_retriever.DATABASE_NAME,
                         os.getenv("DATABASE_NAME", "agent_create"))


if __name__ == "__main__":
    unittest.main()