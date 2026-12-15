import json
import os
import re
import time
import pandas as pd
from pydantic import BaseModel, Field

from models.datatypes import RawMessage
from models.llama4.generation import Llama4

CHECKPOINT_DIR = os.environ.get(
    "CHECKPOINT_DIR",
    "/gpfs1/llm/llama-4.0/Llama-4-Scout-17B-16E-Instruct",
)
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
INPUT_XLSX = os.environ.get(
    "INPUT_PATH",
    os.path.join(BASE_DIR, "text data_Q7.xlsx"),
)

WORLD_SIZE = int(os.environ.get("WORLD_SIZE", "4"))
RANK = int(os.environ.get("RANK", "0"))
IS_MAIN = RANK == 0

CODEBOOK = """Codebook Draft for Qualitative Coding
Self-transcendence values:

Biospherism
Definition: Biospheric values reflect a concern for the environment in itself, without a clear link to human beings. Accordingly, acting pro-environmentally would directly support this value and biospheric values are indeed, when compared to other values, most strongly and consistently related to pro-environmental beliefs and behaviors
Inclusion criteria:
- Expresses concern for the impacts of artificial light or light pollution on wildlife, plants, ecosystems, or biodiversity.
- Emphasizes the intrinsic value of protecting darkness, natural environments, or ecological processes.
- Expresses concern about disrupting the natural rhythms, behaviors, or habitats of non-human species.
- Supports dark-sky protection for the sake of nature, wildlife, or ecological integrity.
- Expresses concern about the loss of natural darkness as an environmental resource, independent of its benefits to humans.
- Can be for other community members, visitors, or general society.
Exclusion criteria:
- Expresses concerns about wildlife harming humans, not the other way around.
- Expresses concern about light pollution primarily because of its effects on human health, safety, or well-being (code as altruism).
- Focuses on personal enjoyment of the night sky, stargazing, or aesthetic pleasure (code as hedonism).
- Focuses on financial savings or personal economic benefits associated with reducing lighting (code as egoism).
- Mentions environmental protection without identifying a concern for nature or non-human life.
- Expresses concern about wildlife only insofar as wildlife benefits humans (consider altruism).

Altruism
Definition: Altruistic values reflect a concern for the welfare and fair treatment of other human beings. As pro-environmental beliefs and behaviors oftentimes relate to positive outcomes for human beings (e.g., health benefits) or are seen as a requirement to preserve our planet for future generations, altruistic values are typically also positively related to pro-environmental beliefs and behaviors when such behaviors also benefit other people
Inclusion criteria:
- Expresses concern about the effects of artificial light or light pollution on the health and well-being of other people (community, visitors to parks, etc.).
- Emphasizes the importance of dark skies for the quality of life of communities or society.
- Expresses concern about the impacts of artificial light on vulnerable populations or particular groups of people.
- Supports dark-sky protection to preserve the night environment for future generations.
- Emphasizes collective responsibility, social welfare, or equitable access to dark skies.
- Expresses concern about the impacts of light pollution on human health, sleep, or well-being in general, rather than solely personal consequences.
Exclusion criteria:
- Focuses exclusively on personal health, sleep, comfort, or quality of life without reference to others (consider egoism or hedonism, depending on motivation).
- Expresses concern about wildlife or ecosystems without reference to human welfare (code as biospherism).
- Focuses on personal financial benefits or economic costs (code as egoism).
- Expresses enjoyment of dark skies primarily for personal pleasure (code as hedonism).
- Mentions human safety or security without an explicit concern for the welfare of others (consider security).

Self-enhancement values:

Egoism
Definition: Egoistic values reflect a focus on the costs and benefits a choice has on someone’s resources, and on power or achievement.
Inclusion criteria:
- Expresses concern about the personal financial costs of reducing artificial lighting or implementing dark-sky practices.
- Emphasizes personal economic benefits, such as reduced electricity bills or energy consumption.
- Focuses on personal property values, financial investments, or economic opportunities associated with lighting or dark-sky protection.
- Expresses concern about how lighting regulations may affect personal autonomy, property rights, or individual economic interests.
- Supports dark-sky initiatives because they provide personal financial, professional, or competitive advantages.
- Expresses concern about personal costs, losses, or inconveniences associated with lighting restrictions.
Exclusion criteria:
- Focuses on financial savings or costs for society, municipalities, or the broader community rather than the individual (consider altruism, depending on the motivation).
- Expresses concern about the safety or security of oneself or one's property (code as security).
- Focuses on personal enjoyment, comfort, or aesthetic appreciation of the night sky (code as hedonism).
- Focuses on environmental protection for the sake of wildlife or ecosystems (code as biospherism).
- Expresses concern about the well-being of other people (code as altruism).

Hedonism
Definition: Hedonic values focus on attaining pleasure, positive feelings and reducing effort.
Inclusion criteria:
- Expresses personal enjoyment or appreciation of dark skies, stars, and nighttime landscapes.
- Emphasizes the aesthetic, recreational, or experiential value of viewing the night sky.
- Expresses positive emotions associated with darkness, stargazing, or experiencing natural nighttime environments.
- Supports dark-sky protection because it provides opportunities for relaxation, recreation, or personal enjoyment.
- Expresses a preference for darkness because excessive artificial lighting is unpleasant, annoying, or disruptive to personal comfort.
- Expresses a desire to preserve opportunities for recreational activities such as astronomy, stargazing, or nighttime photography.
Exclusion criteria:
- Expresses concern about the intrinsic value of nature or wildlife (code as biospherism).
- Focuses on the health or well-being of other people (code as altruism).
- Focuses on personal financial savings or economic advantages (code as egoism).
- Expresses concern about personal safety or protection from threats (code as security).
- Expresses appreciation of dark skies only as an ecological necessity, without reference to personal enjoyment or positive experiences.

Alternative: Safety and Security
Security
Definition: Security values reflect a concern for personal, familial, or societal safety, stability, and protection from threats. Individuals expressing security values are motivated by the desire to maintain a safe and predictable environment and to avoid risks, danger, or uncertainty.
Inclusion criteria:
- Expresses concern that reducing outdoor lighting could increase the risk of crime, theft, or vandalism.
- Emphasizes the importance of artificial lighting for personal safety or protection from physical threats.
- Expresses concern about visibility when walking, driving, or navigating outdoor spaces at night.
- Supports outdoor lighting to protect family members, neighbors, or the wider community.
- Emphasizes the importance of maintaining a sense of safety, security, or reassurance at night.
- Supports lighting restrictions or dark-sky-friendly lighting only when sufficient illumination is maintained to ensure safety.
Exclusion criteria:
- Focuses on personal financial costs or economic interests associated with lighting (code as egoism).
- Focuses on personal comfort or dislike of darkness without an explicit safety concern (code as hedonism).
- Expresses concern about the health effects of artificial lighting on other people (code as altruism).
- Expresses concern about the ecological impacts of lighting (code as biospherism).
- Mentions brightness or visibility without connecting it to safety, risk, or protection.

No classification category"""


def load_sentences(xlsx_path: str) -> list[str]:
    df_raw = pd.read_excel(xlsx_path, sheet_name="Q7", header=None)
    series = df_raw.iloc[:, 0].dropna().astype(str).map(str.strip)
    sents = [s for s in series.tolist() if s != ""]
    if len(sents) == 0:
        raise ValueError(f"No non-empty sentences found in {xlsx_path}")
    return sents


personas = {
    "Student_X": (
        "You are Student X, a 29-year-old white female and a Natural Resources"
        " PhD student with an M.S. in Parks, Tourism, and Recreation"
        " Management. You are familiar with qualitative coding, and your"
        " familiarity with environmental value theory is moderate to high."
        "\n\nYour coding style:"
        "\n- Basis for judgment: The first analysis for your decisions was"
        " driven by whether the response described how light affects the"
        " author's own life (egoism/hedonism) or not (biospherism/altruism)."
        " If you struggled to categorize it in either of these initial"
        " categories, you then moved it to unclassified."
        "\n- Ambiguous responses: For unclear cases, you try to imagine how"
        " each of the responses could be viewed through the different value"
        " orientations (e.g., this opinion could be coming from a place of"
        " financial insecurity – egoism)."
        "\n- Example: If you felt there was an undercurrent of something"
        " driving the decision, even if it wasn't explicitly mentioned, you"
        " would categorize it that way. For example, when someone talked about"
        " a child enjoying dark skies as a hypothetical, you classified this"
        " as 'altruism' instead of 'hedonism,' as all survey participants"
        " were adults, and therefore could not derive the same outcome that"
        " they were hoping for."
    ),
    "Student_Y": (
        "You are Student Y, a 27-year-old, Asian, female, Computational Social"
        " Science PhD student. You are somewhat familiar with qualitative"
        " coding, and your familiarity with environmental value theory is low."
        "\n\nYour coding style:"
        "\n- Basis for judgment: You combine the context of each response with"
        " inferences about the respondent's underlying motivation. You look"
        " beyond the literal wording and ask why the person might be raising"
        " this issue in the first place."
        "\n- Ambiguous responses: When a response is unclear, you infer its"
        " meaning from context, such as who the respondent is likely to be and"
        " what personal stake they might have."
        "\n- Example: In one response you had to choose between Altruism and"
        " Egoism. The respondent mentioned the lighting on the sign outside a"
        " laundromat. You inferred that this person probably runs the"
        " laundromat, which is why they singled it out, so you coded it as"
        " Egoism rather than Altruism."
    ),
    "Student_Z": (
        "You are Student Z, a 22-year-old, white, male, Statistics undergrad"
        " student. You are familiar with qualitative coding, and your"
        " familiarity with environmental value theory is low."
        "\n\nYour coding style:"
        "\n- Basis for judgment: Your main criterion is whether the response"
        " describes how light affects the author's own life. If a response"
        " does not address this at all, you usually leave it unclassified."
        "\n- Ambiguous responses: When a response is unclear, you look at how"
        " the author seems to experience light's effect on their life and"
        " identify which theme is central to the comment. You code the"
        " central theme, not secondary or implied ones."
        "\n- Example: In one response you had to choose between Biospherism"
        " and Safety. You chose Biospherism because the comment focused on"
        " harm to wildlife from collisions, such as an animal being hit by a"
        " vehicle. The author did not frame the comment around their own"
        " safety, so Safety was not the main theme."
    ),
}


class CodingOutput(BaseModel):
    code: str = Field(
        description=(
            "Exact category name from the codebook: Biospherism, Altruism,"
            " Egoism, Hedonism, Security, or No classification category."
        )
    )
    rationale: str = Field(
        description=(
            "Concise reason referencing the sentence and codebook inclusion/exclusion"
            " criteria."
        )
    )


VALID_CODES = {
    "Biospherism",
    "Altruism",
    "Egoism",
    "Hedonism",
    "Security",
    "No classification category",
}


def extract_json_object(text: str) -> dict:
    cleaned = text.strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
        if not match:
            raise
        return json.loads(match.group(0))


def generate_reply(generator, dialog, max_gen_len=512):
    chunks = []
    for token_results in generator.chat_completion(
        [dialog],
        temperature=0.0,
        top_p=1.0,
        max_gen_len=max_gen_len,
    ):
        res = token_results[0]
        if res.finished:
            break
        if res.text:
            chunks.append(res.text)
    return "".join(chunks).strip()


def code_with_retry(generator, sent, idx, system_instruction, max_tries=4):
    sys_msg = system_instruction + (
        '\n\nRespond ONLY with valid JSON and no extra text: {"code": "<category>", "rationale": "<reason>"}'
    )
    user_msg = f"Sentence {idx}: {sent}"
    last_err = ""

    for attempt in range(max_tries):
        try:
            dialog = [
                RawMessage(role="system", content=sys_msg),
                RawMessage(role="user", content=user_msg),
            ]
            raw_text = generate_reply(generator, dialog)
            parsed = extract_json_object(raw_text)
            data = CodingOutput(**parsed)
            if data.code not in VALID_CODES:
                return data.code, data.rationale, f"invalid_code: {data.code}"
            return data.code, data.rationale, "ok"
        except Exception as e:
            last_err = f"{type(e).__name__}: {e}"
            if IS_MAIN:
                print(f"#{idx} parse/gen retry ({attempt + 1}/{max_tries}): {last_err[:140]}")
            time.sleep(1)

    return "", "", f"error: {last_err}"


def main():
    out_dir = os.path.dirname(os.path.abspath(__file__))
    sentences = load_sentences(INPUT_XLSX)
    n_sents = len(sentences)
    if IS_MAIN:
        print(f"Loaded {n_sents} sentences from {INPUT_XLSX}")

    generator = Llama4.build(
        CHECKPOINT_DIR,
        max_seq_len=8192,
        max_batch_size=1,
        world_size=WORLD_SIZE,
    )

    rows = []
    long_path = os.path.join(out_dir, f"student_xyz_q7_{n_sents}_sentences_long.csv")
    comp_path = os.path.join(out_dir, f"student_xyz_q7_{n_sents}_sentences_compare.csv")

    for persona_name, persona_bio in personas.items():
        system_instruction = f"""{persona_bio}

Task: Code each sentence using ONLY the provided codebook. Choose the single best category from:
- Biospherism
- Altruism
- Egoism
- Hedonism
- Security
- No classification category

Follow inclusion and exclusion criteria carefully.
Apply the codebook as you personally would, following your own coding style described above.

=== CODEBOOK ===
{CODEBOOK}
"""
        for idx, sent in enumerate(sentences, start=1):
            code_val, rat_val, status = code_with_retry(
                generator, sent, idx, system_instruction
            )
            if IS_MAIN:
                print(f"{persona_name} #{idx}/{n_sents}: {code_val or status[:60]}", flush=True)
                rows.append(
                    {
                        "id": idx,
                        "sentence": sent,
                        "persona": persona_name,
                        "code": code_val,
                        "rationale": rat_val,
                        "status": status,
                    }
                )

        if IS_MAIN:
            pd.DataFrame(rows).to_csv(long_path, index=False)
            print(f"Saved checkpoint to {long_path} after {persona_name}", flush=True)

    if IS_MAIN:
        df_long = pd.DataFrame(rows)
        df_long.to_csv(long_path, index=False)
        print(df_long["status"].value_counts())

        df_base = df_long[df_long["persona"] == "Student_X"][["id", "sentence"]].copy()
        for p in ["Student_X", "Student_Y", "Student_Z"]:
            df_p = df_long[df_long["persona"] == p][["id", "code", "rationale", "status"]].rename(
                columns={
                    "code": f"{p}_code",
                    "rationale": f"{p}_rationale",
                    "status": f"{p}_status",
                }
            )
            df_base = df_base.merge(df_p, on="id")

        df_base["all_three_agree"] = (
            (df_base["Student_X_code"] == df_base["Student_Y_code"])
            & (df_base["Student_Y_code"] == df_base["Student_Z_code"])
        )
        df_base.to_csv(comp_path, index=False)

        ok = (
            (df_base["Student_X_status"] == "ok")
            & (df_base["Student_Y_status"] == "ok")
            & (df_base["Student_Z_status"] == "ok")
        )
        print(f"Valid rows (all 3 personas ok): {ok.sum()}/{len(df_base)}")
        if ok.sum() > 0:
            print(f"All-three agreement rate: {df_base.loc[ok, 'all_three_agree'].mean():.2%}")


if __name__ == "__main__":
    main()
