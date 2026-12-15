"""
Live Memory Learning Validation Experiment for Mark MSIE
Validates:
1. Clean memory initialization and reset.
2. Controlled defect recording with pattern, correction, domain, tags, and timestamps.
3. Disk schema verification (JSON persistence).
4. Cold system restart recovery (reloading QualityLearningMemory from disk).
5. Keyword and domain retrieval for related task.
6. Proactive prompt injection formatting via MSIE Orchestrator.
7. Noise/irrelevant query rejection.
8. Duplicate pattern prevention with occurrence counting and timestamp updates.
"""

import os
import sys
import time
import json
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from backend.msie.learning_memory import quality_learning_memory, QualityLesson
from backend.msie.orchestrator import msie_orchestrator

def run_memory_validation():
    print("=== STARTING MSIE LEARNING MEMORY VALIDATION EXPERIMENT ===")
    
    memory = quality_learning_memory
    lessons_path = memory._lessons_file
    print(f"Memory storage path: {lessons_path}")

    # 1. Clear test memory to start fresh
    print("\n[Step 1] Initializing clean memory store...")
    memory.clear_for_testing()
    assert memory.count() == 0, "Memory should start empty"
    print("  [OK] Clean memory initialized.")

    # 2. Add an empirical lesson learned from a code edge-case defect
    print("\n[Step 2] Storing empirical lesson in quality memory...")
    pattern = "Binary search implementation crashes with IndexError or fails on empty array or target out of bounds."
    correction = "Always validate array bounds and empty lists (if not arr: return -1) before binary search loop."
    domain = "CODE_GENERATION"

    lesson1 = memory.record_lesson(
        pattern=pattern,
        correction=correction,
        domain=domain,
        verified=True
    )
    assert lesson1 is not None, "Lesson should be recorded"
    assert lesson1.occurrences == 1, "Initial occurrences should be 1"
    assert memory.count() == 1, "Memory should contain exactly 1 lesson"
    print(f"  [OK] Recorded lesson ID: {lesson1.id} (Domain: {lesson1.domain}, Tags: {lesson1.tags})")

    # 3. Verify Schema Integrity on Disk
    print("\n[Step 3] Verifying disk schema persistence...")
    assert lessons_path.exists(), f"File {lessons_path} must exist"
    with open(lessons_path, "r", encoding="utf-8") as f:
        disk_data = json.load(f)
    assert len(disk_data) == 1, "Disk should have 1 lesson entry"
    disk_item = list(disk_data.values())[0]
    required_keys = ["id", "pattern", "correction", "domain", "tags", "occurrences", "first_seen", "last_seen", "verified"]
    for k in required_keys:
        assert k in disk_item, f"Missing required schema key '{k}' on disk"
    print("  [OK] Full JSON schema verified on disk with all required fields.")

    # 4. Simulate Cold System Restart
    print("\n[Step 4] Simulating cold restart (reloading memory instance from disk)...")
    from backend.msie.learning_memory import QualityLearningMemory
    reloaded_memory = QualityLearningMemory()
    quality_learning_memory._load_lessons()
    assert reloaded_memory.count() == 1, "Reloaded memory should have 1 lesson"
    reloaded_item = reloaded_memory.get_all_lessons()[0]
    assert reloaded_item["id"] == lesson1.id
    assert reloaded_item["occurrences"] == 1
    print("  [OK] Cold restart simulation successful. Memory perfectly preserved.")

    # 5. Retrieve Relevant Lesson for Related Task
    print("\n[Step 5] Querying memory for related task...")
    related_prompt = "Write a python binary search algorithm that finds the target element in an array."
    relevant = reloaded_memory.retrieve_relevant_lessons(prompt=related_prompt, domain=domain, max_lessons=3)
    assert len(relevant) >= 1, "Should retrieve at least 1 relevant lesson for binary search"
    assert "binary search" in relevant[0].lower() or "bounds" in relevant[0].lower()
    print(f"  [OK] Retrieved {len(relevant)} relevant lesson(s) matching query:")
    print(f"       Guideline: {relevant[0]}")

    # 6. Verify Proactive Prompt Injection
    print("\n[Step 6] Testing proactive prompt injection format...")
    injection_text = msie_orchestrator.get_prompt_injection_guidelines(related_prompt, task_type_str="code")
    assert "[Learned Quality Guidelines" in injection_text
    assert "Always validate array bounds" in injection_text
    print("  [OK] Proactive prompt injection formatted correctly:")
    print("----------------------------------------------------------------------")
    print(injection_text.strip())
    print("----------------------------------------------------------------------")

    # 7. Semantic Rejection of Irrelevant Lessons
    print("\n[Step 7] Testing semantic rejection of irrelevant lessons...")
    unrelated_prompt = "What is the capital of France and what are its top museums?"
    irrelevant = reloaded_memory.retrieve_relevant_lessons(prompt=unrelated_prompt, domain="GENERAL_CHAT", max_lessons=3)
    assert len(irrelevant) == 0, f"Expected 0 lessons for unrelated query, got {len(irrelevant)}"
    print("  [OK] Irrelevant query correctly returned 0 lessons (noise rejected).")

    # 8. Duplicate Prevention & Frequency Increment
    print("\n[Step 8] Testing deduplication and occurrence counting...")
    dup_pattern = "Binary search implementation crashes with IndexError on empty array."
    dup_correction = "Always validate array bounds and empty lists (if not arr: return -1) before binary search loop."
    lesson_dup = reloaded_memory.record_lesson(pattern=dup_pattern, correction=dup_correction, domain=domain)
    assert reloaded_memory.count() == 1, "Duplicate pattern should be merged into existing lesson"
    assert lesson_dup.occurrences == 2, f"Occurrences should increment to 2, got {lesson_dup.occurrences}"
    print(f"  [OK] Deduplication successful. Lesson count remained 1, occurrences incremented to {lesson_dup.occurrences}.")

    # Save validation report
    report = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "status": "ALL_TESTS_PASSED",
        "tests_executed": [
            "Clean initialization",
            "Empirical lesson recording",
            "Disk schema verification",
            "Cold system restart recovery",
            "Relevance retrieval for related query",
            "Proactive prompt injection formatting",
            "Irrelevant noise rejection",
            "Deduplication & occurrence incrementing"
        ],
        "total_passed": 8,
        "sample_guideline": relevant[0],
        "sample_injection": injection_text
    }
    with open("memory_learning_validation_results.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print("\n=== ALL 8 MEMORY LEARNING VALIDATION TESTS PASSED ===")
    return report

if __name__ == "__main__":
    run_memory_validation()
