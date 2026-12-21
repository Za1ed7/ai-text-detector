from __future__ import annotations

import pandas as pd
import pytest


@pytest.fixture
def small_training_frame() -> pd.DataFrame:
    human = [
        "I wrote this note after my shift and forgot to buy milk.",
        "The meeting moved to Friday because the supplier is late.",
        "My brother fixed the old bicycle before lunch yesterday.",
        "We planted tomatoes near the back fence this spring.",
        "I usually take the early train when it rains.",
        "The package arrived with a torn corner and a handwritten note.",
        "Our class discussed the book and argued about the final chapter.",
        "I made coffee, opened the window, and started the report.",
        "The dog hid the ball under the sofa again.",
        "We changed the recipe after the first batch tasted too salty.",
    ]
    ai = [
        "In conclusion, this comprehensive overview highlights the importance of effective communication.",
        "Furthermore, it is essential to consider several factors when evaluating this complex situation.",
        "This article provides a detailed analysis of the key elements and their potential implications.",
        "Moreover, organizations should implement a structured approach to achieve optimal outcomes.",
        "The following discussion explores the benefits and challenges associated with this important topic.",
        "It is important to note that various considerations may influence the overall effectiveness of the process.",
        "This comprehensive guide presents practical strategies designed to support informed decision making.",
        "Ultimately, a balanced perspective can help individuals understand the broader context.",
        "In summary, the proposed framework offers a systematic way to address the identified challenges.",
        "These findings demonstrate the value of careful planning and continuous improvement.",
    ]
    return pd.DataFrame({"text": human + ai, "generated": [0] * len(human) + [1] * len(ai)})
