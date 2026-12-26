"""Deterministic generator for the frozen 1,224-chunk trilingual KZ/RU/EN corpus.

Covers three non-overlapping public-domain / benchmark domains:
1. Kazakhstan Labor Code (Трудовой кодекс РК / ҚР Еңбек кодексі) — 24 articles
2. eGov.kz Public Service Procedures — 15 services
3. Astana Hub Legal & Startup Guides — 12 guides

Each topic produces 8 distinct clause facets across Kazakh (kz), Russian (ru), and English (en),
yielding 51 * 8 * 3 = 1,224 deterministic, article-structured chunks with zero PII.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

Language = Literal["en", "ru", "kz"]
SourceType = Literal["labor_code", "egov_service", "astana_hub"]


@dataclass(frozen=True)
class TrilingualText:
    en: str
    ru: str
    kz: str

    def get(self, lang: Language) -> str:
        return getattr(self, lang)


@dataclass(frozen=True)
class TopicSpec:
    slug: str
    doc_id: str
    source_type: SourceType
    article_ref: str
    effective_date: str
    topic_name: TrilingualText
    core_norm: TrilingualText
    eligibility: TrilingualText
    documents_channel: TrilingualText
    deadlines_sla: TrilingualText
    guarantees_terms: TrilingualText
    obligations_limits: TrilingualText
    exceptions_special: TrilingualText
    disputes_compliance: TrilingualText


FACETS: tuple[tuple[str, str, TrilingualText], ...] = (
    (
        "core_norm",
        "§1",
        TrilingualText(
            en="Core Statutory Rule & Scope",
            ru="Основная норма и сфера действия",
            kz="Негізгі заңнамалық норма және қолдану аясы",
        ),
    ),
    (
        "eligibility",
        "§2",
        TrilingualText(
            en="Eligibility Criteria & Covered Parties",
            ru="Критерии допуска и круг субъектов",
            kz="Қатысу шарттары және қамтылатын тұлғалар",
        ),
    ),
    (
        "documents_channel",
        "§3",
        TrilingualText(
            en="Required Documents & Filing Channel",
            ru="Необходимые документы и канал подачи",
            kz="Қажетті құжаттар және өтініш беру арнасы",
        ),
    ),
    (
        "deadlines_sla",
        "§4",
        TrilingualText(
            en="Statutory Deadlines & Processing Windows",
            ru="Установленные сроки и регламент обработки",
            kz="Белгіленген мерзімдер және қарау уақыты",
        ),
    ),
    (
        "guarantees_terms",
        "§5",
        TrilingualText(
            en="Compensation, Fees & Statutory Guarantees",
            ru="Оплата, сборы и предусмотренные гарантии",
            kz="Өтемақы, алымдар және заңдық кепілдіктер",
        ),
    ),
    (
        "obligations_limits",
        "§6",
        TrilingualText(
            en="Obligations, Caps & Prohibitions",
            ru="Обязанности сторон, лимиты и запреты",
            kz="Тараптардың міндеттері, шектеулер мен тыйымдар",
        ),
    ),
    (
        "exceptions_special",
        "§7",
        TrilingualText(
            en="Exceptions & Special Categories",
            ru="Исключения и особые категории",
            kz="Ерекшеліктер және арнайы санаттар",
        ),
    ),
    (
        "disputes_compliance",
        "§8",
        TrilingualText(
            en="Compliance Review, Renewal & Dispute Resolution",
            ru="Контроль соблюдения, продление и разрешение споров",
            kz="Сақталуын бақылау, ұзарту және дауларды шешу",
        ),
    ),
)


def _labor_code_topics() -> list[TopicSpec]:
    return [
        TopicSpec(
            slug="lc68_working_hours",
            doc_id="kz_labor_code_2015",
            source_type="labor_code",
            article_ref="LC-RK Art. 68",
            effective_date="2025-01-01",
            topic_name=TrilingualText(
                en="Normal Working Hours & Weekly Duration",
                ru="Нормальная продолжительность рабочего времени",
                kz="Қалыпты жұмыс уақытының ұзақтығы",
            ),
            core_norm=TrilingualText(
                en=(
                    "Under Article 68 of the Labor Code of the Republic of Kazakhstan, normal "
                    "working time must not exceed 40 hours per week. Employment contracts may "
                    "establish shorter weekly hours while preserving full base pay."
                ),
                ru=(
                    "Согласно статье 68 Трудового кодекса Республики Казахстан, нормальная "
                    "продолжительность рабочего времени не должна превышать 40 часов в неделю. "
                    "Трудовым договором может быть предусмотрена меньшая норма с сохранением "
                    "оклада."
                ),
                kz=(
                    "Қазақстан Республикасы Еңбек кодексінің 68-бабына сәйкес қалыпты жұмыс "
                    "уақытының ұзақтығы аптасына 40 сағаттан аспауы тиіс. Еңбек шартында "
                    "жалақыны сақтай отырып, одан аз жұмыс аптасы белгіленуі мүмкін."
                ),
            ),
            eligibility=TrilingualText(
                en=(
                    "Applies to all full-time employees working under a five-day or six-day "
                    "workweek "
                    "in Kazakhstan organizations regardless of ownership form."
                ),
                ru=(
                    "Норма распространяется на всех штатных работников при пятидневной и "
                    "шестидневной рабочей неделе в организациях всех форм собственности РК."
                ),
                kz=(
                    "Бұл талап меншік нысанына қарамастан ҚР ұйымдарында бес күндік немесе "
                    "алты күндік жұмыс аптасымен істейтін барлық штаттық қызметкерлерге "
                    "қолданылады."
                ),
            ),
            documents_channel=TrilingualText(
                en=(
                    "Daily shift schedules and workweek type must be recorded in internal labor "
                    "regulations, the written employment contract, and monthly timesheets."
                ),
                ru=(
                    "Режим рабочего времени и вид рабочей недели фиксируются в правилах трудового "
                    "распорядка, трудовом договоре и ежемесячном табеле учета рабочего времени."
                ),
                kz=(
                    "Жұмыс кестесі мен апта түрі ішкі еңбек тәртіптемесі қағидаларында, жазбаша "
                    "еңбек шартында және ай сайынғы жұмыс уақытын есепке алу табелінде бекітіледі."
                ),
            ),
            deadlines_sla=TrilingualText(
                en=(
                    "In a five-day workweek, daily work must not exceed 8 hours; in a six-day "
                    "workweek, daily work is capped at 7 hours on weekdays and 5 hours on Saturday."
                ),
                ru=(
                    "При пятидневной неделе ежедневная смена не превышает 8 часов; при "
                    "шестидневной "
                    "неделе — не более 7 часов в будни и 5 часов накануне выходного."
                ),
                kz=(
                    "Бес күндік жұмыс аптасында күнделікті жұмыс 8 сағаттан, ал алты күндік "
                    "аптада 7 сағаттан және демалыс алдындағы күні 5 сағаттан аспауы керек."
                ),
            ),
            guarantees_terms=TrilingualText(
                en=(
                    "Employees entitled to reduced working hours retain full statutory salary "
                    "rates, social contributions, and paid annual leave accrual."
                ),
                ru=(
                    "Работникам с сокращенной продолжительностью рабочего времени гарантируется "
                    "полная оплата труда, социальные отчисления и начисление отпускного стажа."
                ),
                kz=(
                    "Қысқартылған жұмыс уақыты белгіленген қызметкерлерге толық лауазымдық жалақы, "
                    "әлеуметтік аударымдар және еңбек демалысы өтілі толық сақталады."
                ),
            ),
            obligations_limits=TrilingualText(
                en=(
                    "Employers must maintain accurate daily attendance logs and are prohibited "
                    "from "
                    "requiring unpaid off-the-clock hours beyond the scheduled 40-hour week."
                ),
                ru=(
                    "Работодатель обязан вести точный учет фактически отработанного времени и не "
                    "вправе требовать неоплачиваемую работу сверх 40-часовой нормы."
                ),
                kz=(
                    "Жұмыс беруші нақты жұмыс істелген уақытты дәл есепке алуға міндетті және "
                    "40 сағаттық нормадан тыс ақысыз жұмысқа тартуға тыйым салынады."
                ),
            ),
            exceptions_special=TrilingualText(
                en=(
                    "Reduced caps apply to special groups: 24 hours/week for ages 14-16, 36 "
                    "hours/week "
                    "for ages 16-18, 36 hours/week for hazardous workplaces, and 36 hours/week for "
                    "employees with Group 1 or Group 2 disabilities."
                ),
                ru=(
                    "Сокращенная норма установлена для особых категорий: 24 часа в неделю для лиц "
                    "14–16 лет, 36 часов для лиц 16–18 лет, занятых на вредных работах и лиц с "
                    "инвалидностью первой и второй групп."
                ),
                kz=(
                    "Арнайы санаттар үшін қысқартылған норма: 14–16 жастағыларға аптасына 24 "
                    "сағат, "
                    "16–18 жастағыларға, зиянды еңбек жағдайындағыларға және 1–2 топтағы "
                    "мүгедектігі "
                    "бар қызметкерлерге аптасына 36 сағат белгіленеді."
                ),
            ),
            disputes_compliance=TrilingualText(
                en=(
                    "Disputes over unrecorded hours or excess weekly schedules are reviewed first "
                    "by the workplace conciliation commission and may be audited by the State "
                    "Labor Inspectorate."
                ),
                ru=(
                    "Споры по неучтенным часам и превышению недельной нормы рассматриваются "
                    "согласительной комиссией и подлежат проверке Государственной инспекцией труда."
                ),
                kz=(
                    "Есепке алынбаған сағаттар мен апталық норманың асуы жөніндегі даулар келісім "
                    "комиссиясында қаралып, Мемлекеттік еңбек инспекциясы тарапынан тексеріледі."
                ),
            ),
        ),
        TopicSpec(
            slug="lc77_overtime",
            doc_id="kz_labor_code_2015",
            source_type="labor_code",
            article_ref="LC-RK Art. 77",
            effective_date="2025-01-01",
            topic_name=TrilingualText(
                en="Overtime Work Limits & Written Consent",
                ru="Ограничения сверхурочной работы и согласие работника",
                kz="Үстеме жұмыс шектеулері және жазбаша келісім",
            ),
            core_norm=TrilingualText(
                en=(
                    "Article 77 of the KZ Labor Code permits overtime only with the employee's "
                    "written consent and caps overtime at 2 hours per day (1 hour in hazardous "
                    "jobs)."
                ),
                ru=(
                    "Статья 77 Трудового кодекса РК допускает сверхурочную работу только с "
                    "письменного согласия работника с лимитом не более 2 часов в сутки (1 час на "
                    "вредных работах)."
                ),
                kz=(
                    "ҚР Еңбек кодексінің 77-бабына сәйкес үстеме жұмыс тек қызметкердің жазбаша "
                    "келісімімен рұқсат етіледі және тәулігіне 2 сағаттан (зиянды жұмыста 1 "
                    "сағаттан) аспайды."
                ),
            ),
            eligibility=TrilingualText(
                en=(
                    "Applies to adult employees with no medical contraindications when employer "
                    "issues a formal overtime order outside standard shift boundaries."
                ),
                ru=(
                    "Применяется к совершеннолетним работникам без медицинских противопоказаний "
                    "при привлечении к работе за пределами установленной смены."
                ),
                kz=(
                    "Медициналық қарсы көрсетілімдері жоқ кәмелетке толған қызметкерлерге "
                    "белгіленген ауысымнан тыс жұмысқа тартылған жағдайда қолданылады."
                ),
            ),
            documents_channel=TrilingualText(
                en=(
                    "Requires an employer's written order specifying operational need, signed "
                    "employee consent form, and separate overtime entries in the payroll timesheet."
                ),
                ru=(
                    "Оформляется письменным приказом работодателя, подписанным согласием работника "
                    "и отдельной строкой учета сверхурочных часов в табеле."
                ),
                kz=(
                    "Жұмыс берушінің жазбаша бұйрығымен, қызметкердің қол қойған келісімімен "
                    "және табельде үстеме сағаттарды бөлек көрсету арқылы ресімделеді."
                ),
            ),
            deadlines_sla=TrilingualText(
                en=(
                    "Cumulative overtime cannot exceed 12 hours per calendar month and 120 hours "
                    "per calendar year under standard fixed-schedule accounting."
                ),
                ru=(
                    "Общая продолжительность сверхурочных работ не должна превышать 12 часов в "
                    "месяц и 120 часов в год при стандартном учете рабочего времени."
                ),
                kz=(
                    "Үстеме жұмыстардың жалпы ұзақтығы стандартты есепке алу кезінде айына 12 "
                    "сағаттан және жылына 120 сағаттан аспауы тиіс."
                ),
            ),
            guarantees_terms=TrilingualText(
                en=(
                    "Overtime hours must be compensated at no less than 1.5 times the employee's "
                    "hourly base rate or exchanged for paid rest hours by mutual written agreement."
                ),
                ru=(
                    "Сверхурочные часы оплачиваются не ниже чем в полуторном (1.5x) размере "
                    "часовой ставки либо компенсируются часами отдыха по соглашению сторон."
                ),
                kz=(
                    "Үстеме жұмыс сағаттары сағаттық мөлшерлеменің кемінде бір жарым есе (1.5x) "
                    "мөлшерінде төленеді немесе тараптардың келісімімен демалыс сағаттарымен "
                    "өтеледі."
                ),
            ),
            obligations_limits=TrilingualText(
                en=(
                    "Employers must track cumulative monthly and annual overtime totals per worker "
                    "and stop scheduling overtime once the 12-hour monthly or 120-hour yearly cap "
                    "is reached."
                ),
                ru=(
                    "Работодатель обязан контролировать накопленный лимит и прекратить привлечение "
                    "к сверхурочным работам при достижении 12 часов в месяц или 120 часов в год."
                ),
                kz=(
                    "Жұмыс беруші айлық 12 сағаттық және жылдық 120 сағаттық жиынтық шекті "
                    "бақылап, лимит толғанда үстеме жұмысқа тартуды тоқтатуға міндетті."
                ),
            ),
            exceptions_special=TrilingualText(
                en=(
                    "Pregnant women (with medical certificate), employees under age 18, and "
                    "persons "
                    "with disabilities are strictly prohibited from overtime. Emergency defense or "
                    "disaster response may waive prior written consent."
                ),
                ru=(
                    "Беременных женщин (при наличии справки), несовершеннолетних до 18 лет и лиц "
                    "с инвалидностью запрещено привлекать к сверхурочной работе. Исключение без "
                    "согласия — ликвидация аварий и стихийных бедствий."
                ),
                kz=(
                    "Жүкті әйелдерді (анықтама бойынша), 18 жасқа толмағандарды және мүгедектігі "
                    "бар тұлғаларды үстеме жұмысқа тартуға тыйым салынады. Төтенше жағдайлар мен "
                    "апаттарды жою кезінде алдын ала келісімсіз тартуға рұқсат етіледі."
                ),
            ),
            disputes_compliance=TrilingualText(
                en=(
                    "Unlawful forced overtime or unpaid 1.5x premiums expose the employer to "
                    "administrative fines under the Code of Administrative Offenses and back-pay "
                    "orders."
                ),
                ru=(
                    "Незаконное принуждение к сверхурочной работе или невыплата доплаты 1.5x "
                    "влечет "
                    "административный штраф по КоАП РК и обязательное доначисление заработной "
                    "платы."
                ),
                kz=(
                    "Үстеме жұмысқа заңсыз мәжбүрлеу немесе 1.5x үстемақы төлемеу ҚР ӘҚБтК "
                    "бойынша әкімшілік айыппұл салуға және жалақыны өндіруге әкеп соғады."
                ),
            ),
        ),
        TopicSpec(
            slug="lc88_annual_leave",
            doc_id="kz_labor_code_2015",
            source_type="labor_code",
            article_ref="LC-RK Art. 88",
            effective_date="2025-01-01",
            topic_name=TrilingualText(
                en="Paid Annual Labor Leave Entitlement",
                ru="Ежегодный оплачиваемый трудовой отпуск",
                kz="Жыл сайынғы ақылы еңбек демалысы",
            ),
            core_norm=TrilingualText(
                en=(
                    "Article 88 guarantees a minimum basic paid annual labor leave of 24 calendar "
                    "days per working year unless a longer duration is set by law or collective "
                    "agreement."
                ),
                ru=(
                    "Статья 88 Трудового кодекса РК гарантирует основной оплачиваемый ежегодный "
                    "трудовой отпуск продолжительностью не менее 24 календарных дней."
                ),
                kz=(
                    "ҚР Еңбек кодексінің 88-бабы қызметкерге кемінде 24 күнтізбелік күн "
                    "ұзақтығындағы негізгі ақылы жыл сайынғы еңбек демалысын кепілдендіреді."
                ),
            ),
            eligibility=TrilingualText(
                en=(
                    "Every employee with a valid labor contract accrues annual leave "
                    "proportionally "
                    "from day one of employment, including part-time and remote workers."
                ),
                ru=(
                    "Право на ежегодный оплачиваемый отпуск возникает у каждого работника с "
                    "первого "
                    "дня работы по трудовому договору, включая дистанционных и совместителей."
                ),
                kz=(
                    "Еңбек шарты бойынша жұмыс істейтін әрбір қызметкер, соның ішінде қашықтан "
                    "жұмыс істейтіндер мен қоса атқарушылар бірінші күннен бастап демалыс өтілін "
                    "жинайды."
                ),
            ),
            documents_channel=TrilingualText(
                en=(
                    "Leave dates are scheduled via the annual leave roster or an employee's "
                    "written "
                    "application approved by an HR leave order."
                ),
                ru=(
                    "Отпуск предоставляется согласно утвержденному графику отпусков либо по "
                    "письменному заявлению работника на основании приказа работодателя."
                ),
                kz=(
                    "Демалыс бекітілген демалыс кестесіне сәйкес немесе қызметкердің жазбаша "
                    "өтініші мен жұмыс берушінің бұйрығы негізінде беріледі."
                ),
            ),
            deadlines_sla=TrilingualText(
                en=(
                    "Vacation pay must be disbursed no later than 3 working days before leave "
                    "starts, "
                    "or within 3 working days of order issuance if taken outside the approved "
                    "schedule."
                ),
                ru=(
                    "Отпускные выплачиваются не позднее чем за 3 рабочих дня до начала отпуска, "
                    "а при предоставлении вне графика — не позднее 3 рабочих дней со дня издания "
                    "приказа."
                ),
                kz=(
                    "Демалыс ақысы демалыс басталғанға дейін кемінде 3 жұмыс күні бұрын, ал "
                    "кестеден тыс берілгенде бұйрық шыққан күннен бастап 3 жұмыс күні ішінде "
                    "төленеді."
                ),
            ),
            guarantees_terms=TrilingualText(
                en=(
                    "During paid annual leave, the employee's job position and average daily "
                    "salary "
                    "are preserved; statutory public holidays falling inside leave do not count as "
                    "leave days."
                ),
                ru=(
                    "На время отпуска сохраняется рабочее место и средняя заработная плата; "
                    "праздничные дни, выпавшие на период отпуска, в число дней отпуска не "
                    "включаются."
                ),
                kz=(
                    "Демалыс кезінде жұмыс орны мен орташа жалақы сақталады; демалыс кезеңіне "
                    "сәйкес келетін мереке күндері еңбек демалысы күндеріне есептелмейді."
                ),
            ),
            obligations_limits=TrilingualText(
                en=(
                    "Employers may not deny paid annual leave for two consecutive working years. "
                    "When splitting leave by agreement, one portion must be at least 14 calendar "
                    "days."
                ),
                ru=(
                    "Запрещается непредоставление оплачиваемого ежегодного отпуска в течение двух "
                    "лет подряд. При разделении отпуска на части одна из частей должна быть не "
                    "менее 14 календарных дней."
                ),
                kz=(
                    "Екі жыл қатарынан ақылы еңбек демалысын бермеуге тыйым салынады. Демалысты "
                    "бөліктерге бөлген кезде бір бөлігі кемінде 14 күнтізбелік күн болуы шарт."
                ),
            ),
            exceptions_special=TrilingualText(
                en=(
                    "Additional paid leave of at least 6 calendar days is granted to workers in "
                    "hazardous industries and employees with Group 1 or Group 2 disabilities; "
                    "civil servants receive 30 calendar days."
                ),
                ru=(
                    "Дополнительный оплачиваемый отпуск не менее 6 календарных дней положен "
                    "занятым на вредных производствах и лицам с инвалидностью 1–2 групп; "
                    "гражданским служащим предоставляется 30 календарных дней."
                ),
                kz=(
                    "Зиянды өндірістерде істейтіндерге және 1–2 топтағы мүгедектігі бар "
                    "қызметкерлерге кемінде 6 күнтізбелік күн қосымша демалыс, ал азаматтық "
                    "қызметшілерге 30 күнтізбелік күн демалыс беріледі."
                ),
            ),
            disputes_compliance=TrilingualText(
                en=(
                    "Recall from leave requires the employee's written consent; unused days are "
                    "rescheduled or paid out as compensation upon termination of employment."
                ),
                ru=(
                    "Отзыв из трудового отпуска допускается только с письменного согласия "
                    "работника; неиспользованные дни переносятся либо компенсируются при "
                    "увольнении."
                ),
                kz=(
                    "Еңбек демалысынан шақыртып алу тек қызметкердің жазбаша келісімімен "
                    "жүзеге асады; пайдаланылмаған күндер ауыстырылады немесе жұмыстан босатқанда "
                    "өтеледі."
                ),
            ),
        ),
        TopicSpec(
            slug="lc36_probation",
            doc_id="kz_labor_code_2015",
            source_type="labor_code",
            article_ref="LC-RK Art. 36",
            effective_date="2025-01-01",
            topic_name=TrilingualText(
                en="Probationary Period Duration & Assessment",
                ru="Испытательный срок при приеме на работу",
                kz="Жұмысқа қабылдау кезіндегі сынақ мерзімі",
            ),
            core_norm=TrilingualText(
                en=(
                    "Under Article 36 of the Labor Code, an employment contract may include a "
                    "probationary period of up to 3 months to verify the employee's qualification "
                    "for assigned duties."
                ),
                ru=(
                    "Статья 36 Трудового кодекса РК позволяет установить в трудовом договоре "
                    "испытательный срок до 3 месяцев для проверки соответствия работника "
                    "поручаемой работе."
                ),
                kz=(
                    "Еңбек кодексінің 36-бабы бойынша қызметкердің тапсырылатын жұмысқа "
                    "біліктілігін тексеру үшін еңбек шартында 3 айға дейін сынақ мерзімі "
                    "белгіленуі мүмкін."
                ),
            ),
            eligibility=TrilingualText(
                en=(
                    "Probation applies only when explicitly written into the signed labor contract "
                    "prior to start date; if omitted, the employee is hired without probation."
                ),
                ru=(
                    "Условие об испытательном сроке действует только при прямом указании в "
                    "трудовом договоре; при отсутствии пункта работник считается принятым без "
                    "испытания."
                ),
                kz=(
                    "Сынақ мерзімі туралы талап тек еңбек шартында тікелей жазылғанда ғана "
                    "күшіне енеді; шартта көрсетілмесе қызметкер сынақсыз қабылданған болып "
                    "саналады."
                ),
            ),
            documents_channel=TrilingualText(
                en=(
                    "Negative probation termination requires written notification stating specific "
                    "objective reasons backed by documented performance evaluations or KPI records."
                ),
                ru=(
                    "Расторжение при отрицательном результате испытания оформляется письменным "
                    "уведомлением с указанием конкретных причин и актов оценки выполнения задач."
                ),
                kz=(
                    "Сынақ нәтижесі теріс болғанда шартты бұзу нақты себептері мен жұмыс "
                    "нәтижелерін бағалау актілері көрсетілген жазбаша хабарламамен ресімделеді."
                ),
            ),
            deadlines_sla=TrilingualText(
                en=(
                    "Probation starts on the actual work start date and pauses during documented "
                    "sick leave or other periods of actual absence; if the employee keeps working "
                    "after expiry, probation is automatically passed."
                ),
                ru=(
                    "Срок испытания исчисляется с даты начала работы и приостанавливается на время "
                    "больничного или отсутствия; продолжение работы после истечения срока означает "
                    "успешное прохождение."
                ),
                kz=(
                    "Сынақ мерзімі жұмыс басталған күннен есептеледі және науқастанған не "
                    "жұмыста болмаған кезеңге тоқтатыла тұрады; мерзім аяқталған соң жұмысты "
                    "жалғастыру сынақтан сәтті өткенін білдіреді."
                ),
            ),
            guarantees_terms=TrilingualText(
                en=(
                    "During probation, employees enjoy all Labor Code rights, full contractual "
                    "remuneration, social protection, and workplace safety guarantees."
                ),
                ru=(
                    "В период испытательного срока на работника в полном объеме распространяются "
                    "нормы Трудового кодекса, условия оплаты труда и социальные гарантии."
                ),
                kz=(
                    "Сынақ мерзімі кезеңінде қызметкерге Еңбек кодексінің барлық нормалары, "
                    "толық жалақы төлемі және әлеуметтік кепілдіктер толық қолданылады."
                ),
            ),
            obligations_limits=TrilingualText(
                en=(
                    "Employers cannot extend the statutory 3-month limit by unilateral addendum "
                    "or dismiss a probationary employee without substantiated written grounds."
                ),
                ru=(
                    "Работодатель не вправе продлевать предельный 3-месячный срок в одностороннем "
                    "порядке или увольнять работника без документально подтвержденных оснований."
                ),
                kz=(
                    "Жұмыс беруші 3 айлық шекті мерзімді біржақты ұзартуға немесе құжатпен "
                    "дәлелденбеген негізсіз себеппен қызметкерді босатуға құқылы емес."
                ),
            ),
            exceptions_special=TrilingualText(
                en=(
                    "For organization heads, their deputies, chief accountants, and branch "
                    "directors, the maximum probationary period may be extended up to 6 months."
                ),
                ru=(
                    "Для руководителей организаций, их заместителей, главных бухгалтеров и "
                    "руководителей филиалов испытательный срок может быть увеличен до 6 месяцев."
                ),
                kz=(
                    "Ұйым басшылары, олардың орынбасарлары, бас бухгалтерлер және филиал "
                    "басшылары үшін сынақ мерзімі 6 айға дейін ұзартылуы мүмкін."
                ),
            ),
            disputes_compliance=TrilingualText(
                en=(
                    "Employees contesting unsubstantiated probation dismissal may file a claim "
                    "with the conciliation commission within 3 months for reinstatement and back "
                    "pay."
                ),
                ru=(
                    "Работник вправе оспорить необоснованное увольнение по итогам испытания в "
                    "согласительной комиссии в течение 3 месяцев с требованием восстановления."
                ),
                kz=(
                    "Сынақ қорытындысы бойынша негізсіз босатылған қызметкер 3 ай ішінде келісім "
                    "комиссиясына жүгініп, жұмысқа қайта орналасуды талап ете алады."
                ),
            ),
        ),
        TopicSpec(
            slug="lc52_employer_termination",
            doc_id="kz_labor_code_2015",
            source_type="labor_code",
            article_ref="LC-RK Art. 52",
            effective_date="2025-01-01",
            topic_name=TrilingualText(
                en="Employer-Initiated Termination Grounds & Notice",
                ru="Расторжение трудового договора по инициативе работодателя",
                kz="Жұмыс берушінің бастамасымен еңбек шартын бұзу",
            ),
            core_norm=TrilingualText(
                en=(
                    "Article 52 lists exhaustive statutory grounds for employer-initiated "
                    "termination, including company liquidation, headcount reduction, proven "
                    "unsuitability, and unexcused absence of 3 or more consecutive hours."
                ),
                ru=(
                    "Статья 52 Трудового кодекса РК содержит исчерпывающий перечень оснований "
                    "увольнения по инициативе работодателя: ликвидация, сокращение штата, "
                    "несоответствие квалификации и прогул от 3 часов подряд."
                ),
                kz=(
                    "Еңбек кодексінің 52-бабы жұмыс берушінің бастамасымен шартты бұзудың "
                    "толық тізбесін бекітеді: ұйымды тарату, штат қысқарту, біліктілікке сәйкес "
                    "келмеу және қатарынан 3 сағаттан астам себепсіз жұмыста болмау."
                ),
            ),
            eligibility=TrilingualText(
                en=(
                    "Applies to all employers in Kazakhstan seeking to terminate either indefinite "
                    "or fixed-term contracts prior to natural expiry."
                ),
                ru=(
                    "Распространяется на всех работодателей РК при досрочном прекращении "
                    "бессрочных и срочных трудовых договоров."
                ),
                kz=(
                    "Мерзімсіз және белгілі бір мерзімге жасалған еңбек шарттарын мерзімінен "
                    "бұрын тоқтататын барлық ҚР жұмыс берушілеріне қолданылады."
                ),
            ),
            documents_channel=TrilingualText(
                en=(
                    "Employer must deliver a signed written termination notice, issue a formal "
                    "termination order, and provide a certified copy within 3 working days."
                ),
                ru=(
                    "Работодатель обязан вручить письменное уведомление, издать приказ о "
                    "расторжении и выдать его копию работнику в течение 3 рабочих дней."
                ),
                kz=(
                    "Жұмыс беруші жазбаша хабарлама тапсырып, еңбек шартын бұзу туралы бұйрық "
                    "шығаруға және оның көшірмесін 3 жұмыс күні ішінде қызметкерге беруге міндетті."
                ),
            ),
            deadlines_sla=TrilingualText(
                en=(
                    "For company liquidation or staff reduction, written notice must be served "
                    "at least 1 month before termination unless a longer period is set in contract."
                ),
                ru=(
                    "При ликвидации или сокращении численности работодатель обязан письменно "
                    "уведомить работника не менее чем за 1 месяц до даты расторжения."
                ),
                kz=(
                    "Ұйым таратылғанда немесе штат қысқартылғанда жұмыс беруші қызметкерді "
                    "шарт бұзылардан кемінде 1 ай бұрын жазбаша ескертуге міндетті."
                ),
            ),
            guarantees_terms=TrilingualText(
                en=(
                    "Final settlement including earned wages, unused annual leave payout, and "
                    "applicable severance compensation must be paid within 3 working days after "
                    "termination."
                ),
                ru=(
                    "Полный расчет (зарплата, компенсация за неиспользованный отпуск и выходное "
                    "пособие) выплачивается не позднее 3 рабочих дней после прекращения договора."
                ),
                kz=(
                    "Толық есеп айырысу (жалақы, пайдаланылмаған демалыс өтемақысы және жұмыстан "
                    "шығу жәрдемақысы) шарт тоқтатылғаннан кейін 3 жұмыс күні ішінде төленеді."
                ),
            ),
            obligations_limits=TrilingualText(
                en=(
                    "Under Article 54, termination by employer is strictly prohibited while the "
                    "employee is on temporary disability sick leave or paid annual labor leave."
                ),
                ru=(
                    "По статье 54 запрещается увольнение по инициативе работодателя в период "
                    "временной нетрудоспособности (больничного) и пребывания работника в отпуске."
                ),
                kz=(
                    "54-бапқа сәйкес қызметкер уақытша еңбекке жарамсыздық (науқастану) кезеңінде "
                    "және ақылы жыл сайынғы еңбек демалысында болған кезде жұмыстан босатуға тыйым "
                    "салынады."
                ),
            ),
            exceptions_special=TrilingualText(
                en=(
                    "Pregnant women, women with children under age 3, single mothers raising a "
                    "child under 14 (or child with disability under 18) are protected from layoff "
                    "except in complete company liquidation."
                ),
                ru=(
                    "Беременные женщины, матери детей до 3 лет и одинокие матери с ребенком до "
                    "14 лет (или ребенком с инвалидностью до 18 лет) защищены от сокращения штата, "
                    "кроме случая полной ликвидации организации."
                ),
                kz=(
                    "Жүкті әйелдермен, 3 жасқа дейінгі баласы бар аналармен, 14 жасқа дейінгі "
                    "баланы (немесе 18 жасқа дейінгі мүгедектігі бар баланы) жалғыз тәрбиелеп "
                    "отырған аналармен штат қысқарту бойынша шарт бұзуға тыйым салынады (таратудан "
                    "басқа)."
                ),
            ),
            disputes_compliance=TrilingualText(
                en=(
                    "Wrongful dismissal claims are brought to the conciliation commission within "
                    "1 month of receiving the termination order; reinstatement awards up to 6 "
                    "months back pay."
                ),
                ru=(
                    "Споры о незаконном увольнении подаются в согласительную комиссию в течение "
                    "1 месяца со дня вручения копии приказа; при восстановлении взыскивается "
                    "средний заработок до 6 месяцев."
                ),
                kz=(
                    "Заңсыз босату туралы даулар бұйрық көшірмесін алған күннен бастап 1 ай "
                    "ішінде келісім комиссиясына беріледі; қайта орналастырғанда 6 айға дейінгі "
                    "орташа жалақы өндіріледі."
                ),
            ),
        ),
        TopicSpec(
            slug="lc56_resignation",
            doc_id="kz_labor_code_2015",
            source_type="labor_code",
            article_ref="LC-RK Art. 56",
            effective_date="2025-01-01",
            topic_name=TrilingualText(
                en="Employee-Initiated Resignation & Notice Period",
                ru="Увольнение по инициативе работника и срок уведомления",
                kz="Қызметкердің бастамасымен жұмыстан шығу тәртібі",
            ),
            core_norm=TrilingualText(
                en=(
                    "Article 56 grants every employee the right to resign voluntarily by giving "
                    "the "
                    "employer at least 1 month prior written notice."
                ),
                ru=(
                    "Статья 56 Трудового кодекса РК дает работнику право расторгнуть трудовой "
                    "договор по собственному желанию, письменно уведомив работодателя не менее чем "
                    "за 1 месяц."
                ),
                kz=(
                    "Еңбек кодексінің 56-бабы қызметкерге жұмыс берушіні кемінде 1 ай бұрын "
                    "жазбаша ескертіп, өз бастамасымен еңбек шартын бұзу құқығын береді."
                ),
            ),
            eligibility=TrilingualText(
                en=(
                    "Applies to all employees under indefinite or fixed-term labor contracts; "
                    "mutual written consent allows earlier release before the 1-month window ends."
                ),
                ru=(
                    "Применяется ко всем работникам по бессрочным и срочным договорам; по "
                    "письменному согласию сторон договор может быть расторгнут до истечения месяца."
                ),
                kz=(
                    "Барлық мерзімсіз және мерзімді шарт бойынша қызметкерлерге қолданылады; "
                    "тараптардың жазбаша келісімімен шарт 1 ай өтпей тұрып-ақ бұзылуы мүмкін."
                ),
            ),
            documents_channel=TrilingualText(
                en=(
                    "Submitted as a signed paper resignation letter registered in HR incoming mail "
                    "or an electronic document signed via EDS in the corporate HR system."
                ),
                ru=(
                    "Подается в виде письменного заявления с регистрацией входящего номера в "
                    "кадрах либо электронного заявления, подписанного ЭЦП."
                ),
                kz=(
                    "Кадр қызметінде кіріс нөмірімен тіркелген жазбаша өтініш немесе ЭЦҚ-мен "
                    "қол қойылған электрондық құжат түрінде тапсырылады."
                ),
            ),
            deadlines_sla=TrilingualText(
                en=(
                    "After the 1-month notice period expires, the employee may stop working and "
                    "the employer must issue the termination order and pay all dues within 3 "
                    "working days."
                ),
                ru=(
                    "По истечении 1 месяца уведомления работник вправе прекратить работу, а "
                    "работодатель обязан издать приказ и произвести полный расчет в течение 3 "
                    "рабочих дней."
                ),
                kz=(
                    "1 айлық ескерту мерзімі өткен соң қызметкер жұмысты тоқтатуға құқылы, ал "
                    "жұмыс беруші бұйрық шығарып, 3 жұмыс күні ішінде толық есеп айырысуы тиіс."
                ),
            ),
            guarantees_terms=TrilingualText(
                en=(
                    "Resigning employees receive full pay for worked days plus compensation for "
                    "all accrued unused paid annual leave days."
                ),
                ru=(
                    "При увольнении по собственному желанию работнику выплачивается зарплата за "
                    "отработанное время и компенсация за все неиспользованные дни отпуска."
                ),
                kz=(
                    "Өз еркімен жұмыстан шыққанда қызметкерге нақты істеген уақыты үшін жалақы "
                    "және пайдаланылмаған барлық еңбек демалысы күндеріне өтемақы төленеді."
                ),
            ),
            obligations_limits=TrilingualText(
                en=(
                    "An employer cannot refuse a valid resignation notice or withhold the "
                    "employment record or final wages due to uncompleted handover clearances."
                ),
                ru=(
                    "Работодатель не вправе отказывать в принятии заявления об увольнении или "
                    "задерживать расчет и документы из-за неподписанного обходного листа."
                ),
                kz=(
                    "Жұмыс беруші жұмыстан шығу өтінішін қабылдаудан бас тартуға немесе айналу "
                    "парағына байланысты есеп айырысу мен құжаттарды ұстап қалуға құқылы емес."
                ),
            ),
            exceptions_special=TrilingualText(
                en=(
                    "If the employer fails to fulfill contract terms (such as unpaid wages), the "
                    "employee may give written notice and resign after just 7 working days if "
                    "the breach remains uncured, with 1-month severance pay."
                ),
                ru=(
                    "При невыполнении работодателем условий договора (например, задержке зарплаты) "
                    "работник уведомляет письменно и при неустранении нарушения за 7 рабочих дней "
                    "расторгает договор за 3 рабочих дня с компенсацией в размере 1 месячного "
                    "оклада."
                ),
                kz=(
                    "Жұмыс беруші шарт талаптарын (мысалы, жалақы төлеуді) бұзған жағдайда "
                    "қызметкер жазбаша ескертіп, 7 жұмыс күнінде жойылмаса 3 жұмыс күні ішінде "
                    "1 айлық өтемақымен шартты бұза алады."
                ),
            ),
            disputes_compliance=TrilingualText(
                en=(
                    "An employee may withdraw a resignation notice in writing before the notice "
                    "period expires with employer agreement; delayed settlement triggers daily "
                    "statutory interest."
                ),
                ru=(
                    "В течение срока уведомления заявление может быть отозвано по соглашению "
                    "сторон; "
                    "задержка окончательного расчета влечет начисление пени за каждый день "
                    "просрочки."
                ),
                kz=(
                    "Ескерту мерзімі ішінде өтініш тараптардың келісімімен кері қайтарылуы мүмкін; "
                    "соңғы есеп айырысуды кешіктіру әрбір күн үшін өсімпұл есептеуге әкеледі."
                ),
            ),
        ),
        TopicSpec(
            slug="lc138_remote_work",
            doc_id="kz_labor_code_2015",
            source_type="labor_code",
            article_ref="LC-RK Art. 138",
            effective_date="2025-01-01",
            topic_name=TrilingualText(
                en="Remote & Combined Remote Work Regulation",
                ru="Дистанционная и комбинированная дистанционная работа",
                kz="Қашықтан және аралас қашықтан жұмыс істеу",
            ),
            core_norm=TrilingualText(
                en=(
                    "Article 138 governs remote work and combined remote-office work performed "
                    "outside the employer's premises using information and communication "
                    "technologies."
                ),
                ru=(
                    "Статья 138 Трудового кодекса РК регулирует дистанционную и комбинированную "
                    "работу вне места расположения работодателя с применением ИКТ."
                ),
                kz=(
                    "Еңбек кодексінің 138-бабы ақпараттық-коммуникациялық технологияларды қолдана "
                    "отырып, жұмыс берушінің орналасқан жерінен тыс қашықтан және аралас жұмыс "
                    "істеуді реттейді."
                ),
            ),
            eligibility=TrilingualText(
                en=(
                    "Available to any employee whose job duties can be executed remotely upon "
                    "initial hire or via mutual written addendum to an existing labor contract."
                ),
                ru=(
                    "Доступна любым работникам, чьи функции могут выполняться удаленно, при "
                    "приеме на работу либо по дополнительному соглашению к действующему договору."
                ),
                kz=(
                    "Міндеттерін қашықтан орындауға болатын кез келген қызметкерге жұмысқа "
                    "қабылдану кезінде немесе қолданыстағы шартқа қосымша келісім арқылы "
                    "қолжетімді."
                ),
            ),
            documents_channel=TrilingualText(
                en=(
                    "The labor contract or addendum must define communication channels, equipment "
                    "handover acts, reimbursement rates, and whether working hours are fixed or "
                    "flexible."
                ),
                ru=(
                    "В договоре или допсоглашении фиксируются каналы связи, акт приема-передачи "
                    "оборудования, порядок компенсации расходов и режим доступности работника."
                ),
                kz=(
                    "Шартта немесе қосымша келісімде байланыс арналары, жабдықты қабылдау-тапсыру "
                    "актісі, шығындарды өтеу тәртібі және қолжетімділік кестесі бекітіледі."
                ),
            ),
            deadlines_sla=TrilingualText(
                en=(
                    "Working time for remote employees still respects the 40-hour weekly ceiling, "
                    "and employer communication requests must fall within the agreed availability "
                    "window."
                ),
                ru=(
                    "Для дистанционных работников сохраняется лимит 40 часов в неделю, а служебные "
                    "обращения работодателя ограничиваются согласованным временем доступности."
                ),
                kz=(
                    "Қашықтан жұмыс істейтіндер үшін аптасына 40 сағаттық шек сақталады, ал "
                    "жұмыс берушінің байланысқа шығу талаптары келісілген уақыт шеңберінде болуы "
                    "тиіс."
                ),
            ),
            guarantees_terms=TrilingualText(
                en=(
                    "Employers must provide necessary IT equipment and communication tools or pay "
                    "agreed monetary compensation when employees use personal laptops and internet."
                ),
                ru=(
                    "Работодатель обязан обеспечить работника техникой и связью либо выплачивать "
                    "согласованную компенсацию за использование личного оборудования и интернета."
                ),
                kz=(
                    "Жұмыс беруші қызметкерді техникамен және байланыс құралдарымен қамтамасыз "
                    "етуге немесе жеке компьютер мен интернет шығындарына келісілген өтемақы "
                    "төлеуге міндетті."
                ),
            ),
            obligations_limits=TrilingualText(
                en=(
                    "Remote workers must observe data security and confidentiality clauses and "
                    "remain reachable during agreed fixed hours; salaries cannot be reduced solely "
                    "due to remote mode."
                ),
                ru=(
                    "Дистанционный работник соблюдает конфиденциальность и доступность в рабочие "
                    "часы; снижение оклада исключительно из-за удаленного формата не допускается."
                ),
                kz=(
                    "Қашықтан істейтін қызметкер ақпараттық қауіпсіздік пен байланыс уақытын "
                    "сақтайды; тек қашықтан істеу форматына байланысты жалақыны төмендетуге жол "
                    "берілмейді."
                ),
            ),
            exceptions_special=TrilingualText(
                en=(
                    "During declared states of emergency, quarantines, or force majeure, employers "
                    "may temporarily shift staff to remote work by internal act specifying "
                    "duration."
                ),
                ru=(
                    "В период ЧП, карантина или иных ограничений работодатель вправе временно "
                    "перевести персонал на дистанционную работу своим актом с указанием срока."
                ),
                kz=(
                    "Төтенше жағдай, карантин немесе шектеулер кезінде жұмыс беруші қызметкерлерді "
                    "мерзімін көрсете отырып өз актісімен уақытша қашықтан жұмысқа ауыстыра алады."
                ),
            ),
            disputes_compliance=TrilingualText(
                en=(
                    "Unexplained failure to respond to employer communications within agreed work "
                    "hours may be documented via electronic logs for disciplinary review under "
                    "Article 64."
                ),
                ru=(
                    "Необоснованное отсутствие на связи в согласованные рабочие часы фиксируется "
                    "электронными протоколами и рассматривается в порядке дисциплинарной процедуры."
                ),
                kz=(
                    "Келісілген жұмыс сағаттарында себепсіз байланысқа шықпау электрондық "
                    "хаттамамен "
                    "тіркеліп, 64-бап бойынша тәртіптік тәртіппен қаралады."
                ),
            ),
        ),
        TopicSpec(
            slug="lc99_maternity_leave",
            doc_id="kz_labor_code_2015",
            source_type="labor_code",
            article_ref="LC-RK Art. 99",
            effective_date="2025-01-01",
            topic_name=TrilingualText(
                en="Maternity Leave & Unpaid Childcare Leave",
                ru="Отпуск по беременности и родам и уходу за ребенком",
                kz="Жүктілікке, босануға және бала күтіміне байланысты демалыстар",
            ),
            core_norm=TrilingualText(
                en=(
                    "Article 99 grants 70 calendar days before childbirth and 56 calendar days "
                    "after "
                    "(126 days total), plus unpaid job-protected childcare leave until the child "
                    "turns 3."
                ),
                ru=(
                    "Статья 99 Трудового кодекса РК предоставляет 70 календарных дней до родов и "
                    "56 дней после родов (всего 126 дней), а также отпуск без сохранения зарплаты "
                    "по уходу за ребенком до 3 лет."
                ),
                kz=(
                    "Еңбек кодексінің 99-бабы босанғанға дейін 70 күнтізбелік күн және босанғаннан "
                    "кейін 56 күн (барлығы 126 күн) демалыс, сондай-ақ бала 3 жасқа толғанға дейін "
                    "жалақы сақталмайтын демалыс береді."
                ),
            ),
            eligibility=TrilingualText(
                en=(
                    "Maternity leave applies to pregnant employees; unpaid childcare leave up to "
                    "age 3 may be taken by the mother, father, single parent, or adoptive parent."
                ),
                ru=(
                    "Отпуск по беременности и родам предоставляется беременным работницам; отпуск "
                    "по уходу за ребенком до 3 лет может оформить мать, отец или усыновитель."
                ),
                kz=(
                    "Жүктілік және босану демалысы жүкті қызметкерлерге, ал 3 жасқа дейінгі бала "
                    "күтімі демалысы анасына, әкесіне немесе бала асырап алушыға беріледі."
                ),
            ),
            documents_channel=TrilingualText(
                en=(
                    "Granted upon submission of the official medical temporary disability "
                    "certificate "
                    "(sick-leave sheet) for maternity leave, and a written application plus birth "
                    "certificate for childcare leave."
                ),
                ru=(
                    "Оформляется на основании листа о временной нетрудоспособности (больничного "
                    "по беременности и родам) и письменного заявления со свидетельством о рождении "
                    "ребенка."
                ),
                kz=(
                    "Уақытша еңбекке жарамсыздық парағы негізінде жүктілік демалысы, ал жазбаша "
                    "өтініш пен баланың туу туралы куәлігі бойынша бала күтімі демалысы "
                    "ресімделеді."
                ),
            ),
            deadlines_sla=TrilingualText(
                en=(
                    "An employee returning early from unpaid childcare leave must notify the "
                    "employer in writing at least 1 month before the intended return date."
                ),
                ru=(
                    "При досрочном выходе из отпуска по уходу за ребенком до 3 лет работник обязан "
                    "письменно предупредить работодателя не менее чем за 1 месяц до даты выхода."
                ),
                kz=(
                    "3 жасқа дейінгі бала күтімі демалысынан мерзімінен бұрын жұмысқа шығу үшін "
                    "қызметкер жұмыс берушіні кемінде 1 ай бұрын жазбаша хабардар етуі тиіс."
                ),
            ),
            guarantees_terms=TrilingualText(
                en=(
                    "The employee's job title and position are strictly preserved throughout both "
                    "maternity and childcare leave; State Social Insurance Fund pays income-loss "
                    "benefits."
                ),
                ru=(
                    "За работником сохраняется место работы и должность на весь период отпусков; "
                    "социальные выплаты по потере дохода осуществляются из ГФСС."
                ),
                kz=(
                    "Бүкіл демалыс кезеңінде қызметкердің жұмыс орны мен лауазымы толық сақталады; "
                    "табысынан айырылу бойынша әлеуметтік төлемдер МӘСҚ-дан төленеді."
                ),
            ),
            obligations_limits=TrilingualText(
                en=(
                    "Employers may not terminate or demote an employee on maternity or childcare "
                    "leave and must grant unused annual leave immediately before or after "
                    "maternity leave upon request."
                ),
                ru=(
                    "Работодателю запрещено увольнять или понижать работника в декретном отпуске; "
                    "по заявлению ежегодный отпуск присоединяется непосредственно до или после "
                    "отпуска по родам."
                ),
                kz=(
                    "Декреттік демалыстағы қызметкерді жұмыстан босатуға немесе лауазымын "
                    "төмендетуге тыйым салынады; өтініш бойынша жыл сайынғы демалыс босану "
                    "демалысына қосылып беріледі."
                ),
            ),
            exceptions_special=TrilingualText(
                en=(
                    "In cases of complicated delivery or birth of two or more children, postnatal "
                    "maternity leave increases from 56 to 70 calendar days (140 days total). "
                    "Residents of nuclear-test ecological zones receive extended 170-day leave."
                ),
                ru=(
                    "При осложненных родах или рождении двух и более детей послеродовой отпуск "
                    "увеличивается с 56 до 70 календарных дней (всего 140 дней); в зонах "
                    "радиационного риска продолжительность достигает 170 календарных дней."
                ),
                kz=(
                    "Ауыр босанған немесе екі және одан да көп бала туған жағдайда босанғаннан "
                    "кейінгі демалыс 56-дан 70 күнге ұзарады (барлығы 140 күн); радиациялық "
                    "қауіп аймағында тұратындарға 170 күнтізбелік күн беріледі."
                ),
            ),
            disputes_compliance=TrilingualText(
                en=(
                    "Refusal to restore the same position upon return from childcare leave is an "
                    "actionable violation remediable via the State Labor Inspectorate and courts."
                ),
                ru=(
                    "Отказ в предоставлении прежней должности после выхода из отпуска по уходу "
                    "является грубым нарушением и обжалуется в инспекции труда и суде."
                ),
                kz=(
                    "Бала күтімі демалысынан шыққан соң бұрынғы лауазымын беруден бас тарту "
                    "заң бұзушылық болып табылады және еңбек инспекциясы мен сот арқылы дауланады."
                ),
            ),
        ),
        TopicSpec(
            slug="lc131_severance",
            doc_id="kz_labor_code_2015",
            source_type="labor_code",
            article_ref="LC-RK Art. 131",
            effective_date="2025-01-01",
            topic_name=TrilingualText(
                en="Severance Pay & Job-Loss Compensation",
                ru="Компенсационные выплаты в связи с потерей работы",
                kz="Жұмысынан айырылуына байланысты өтемақы төлемдері",
            ),
            core_norm=TrilingualText(
                en=(
                    "Article 131 mandates job-loss severance compensation equal to 1 average "
                    "monthly salary upon company liquidation, staff reduction, or employer breach."
                ),
                ru=(
                    "Статья 131 Трудового кодекса РК обязывает выплатить компенсацию в размере "
                    "1 средней месячной зарплаты при ликвидации, сокращении штата или нарушении "
                    "условий работодателем."
                ),
                kz=(
                    "Еңбек кодексінің 131-бабы ұйым таратылғанда, штат қысқартылғанда немесе "
                    "жұмыс беруші шарт талаптарын бұзғанда 1 орташа айлық жалақы мөлшерінде "
                    "өтемақы төлеуді міндеттейді."
                ),
            ),
            eligibility=TrilingualText(
                en=(
                    "Paid to employees whose contracts end due to organizational liquidation, "
                    "headcount reduction, production decline, or documented employer contract "
                    "breach."
                ),
                ru=(
                    "Выплачивается работникам, уволенным по ликвидации организации, сокращению "
                    "численности, снижению объема производства или вине работодателя."
                ),
                kz=(
                    "Ұйымның таратылуы, штаттың қысқаруы, өндіріс көлемінің төмендеуі немесе "
                    "жұмыс берушінің кінәсінен шарт бұзылған қызметкерлерге төленеді."
                ),
            ),
            documents_channel=TrilingualText(
                en=(
                    "Calculated automatically by payroll from the termination order citing "
                    "Article 52(1)(1-3) or Article 56(3) and documented on the final payslip."
                ),
                ru=(
                    "Начисляется бухгалтерией на основании приказа о расторжении со ссылкой на "
                    "пп. 1–3 п. 1 ст. 52 или п. 3 ст. 56 и отражается в расчетном листке."
                ),
                kz=(
                    "52-баптың 1-тармағының 1–3-тармақшаларына немесе 56-баптың 3-тармағына "
                    "сілтеме жасалған бұйрық негізінде бухгалтерия автоматты түрде есептейді."
                ),
            ),
            deadlines_sla=TrilingualText(
                en=(
                    "Severance compensation must be transferred alongside final wages within "
                    "3 working days after the employment contract termination date."
                ),
                ru=(
                    "Компенсация в связи с потерей работы перечисляется вместе с окончательным "
                    "расчетом не позднее 3 рабочих дней после даты увольнения."
                ),
                kz=(
                    "Жұмысынан айырылу өтемақысы соңғы есеп айырысумен бірге еңбек шарты "
                    "тоқтатылған күннен кейін 3 жұмыс күні ішінде аударылуы тиіс."
                ),
            ),
            guarantees_terms=TrilingualText(
                en=(
                    "Employment or collective agreements may establish higher severance "
                    "multipliers "
                    "than the statutory 1-month or 2-month floor, but never lower."
                ),
                ru=(
                    "Трудовым или коллективным договором может быть предусмотрен более высокий "
                    "размер компенсации, но не ниже установленного законом минимума."
                ),
                kz=(
                    "Еңбек немесе ұжымдық шартта заңмен белгіленген 1 немесе 2 айлық шектен "
                    "жоғары өтемақы мөлшері көзделуі мүмкін, бірақ төмендетуге болмайды."
                ),
            ),
            obligations_limits=TrilingualText(
                en=(
                    "Employers may not pressure redundant employees to sign mutual-agreement or "
                    "voluntary resignation letters to evade statutory severance payouts."
                ),
                ru=(
                    "Работодателю запрещено принуждать сокращаемых сотрудников к увольнению по "
                    "собственному желанию для уклонения от выплаты выходного пособия."
                ),
                kz=(
                    "Жұмыс берушінің қысқартуға іліккен қызметкерлерді өтемақы төлемеу үшін "
                    "өз еркімен шығуға мәжбүрлеуіне тыйым салынады."
                ),
            ),
            exceptions_special=TrilingualText(
                en=(
                    "When termination is caused by a documented decline in production or services "
                    "worsening the employer's economic state (Art. 52(1)(3)), severance equals "
                    "2 average monthly salaries."
                ),
                ru=(
                    "При расторжении в связи со снижением объема производства, работ и услуг, "
                    "повлекшим ухудшение экономического состояния (пп. 3 п. 1 ст. 52), "
                    "выплачивается "
                    "компенсация в размере 2 средних месячных зарплат."
                ),
                kz=(
                    "Өндіріс, жұмыстар мен қызметтер көлемінің төмендеуіне байланысты экономикалық "
                    "жағдай нашарлап шарт бұзылғанда (52-бап 1-т. 3-тш.) 2 орташа айлық жалақы "
                    "мөлшерінде өтемақы төленеді."
                ),
            ),
            disputes_compliance=TrilingualText(
                en=(
                    "Unpaid severance accrues daily statutory penalty interest and may be enforced "
                    "through the conciliation commission, labor inspectorate order, or civil court."
                ),
                ru=(
                    "Невыплата компенсации влечет начисление ежедневной пени и взыскивается через "
                    "согласительную комиссию, предписание инспектора труда или суд."
                ),
                kz=(
                    "Өтемақыны төлемеу күнделікті өсімпұл есептеуге әкеледі және келісім "
                    "комиссиясы, еңбек инспекторының нұсқамасы немесе сот арқылы өндіріледі."
                ),
            ),
        ),
        TopicSpec(
            slug="lc113_wage_payment",
            doc_id="kz_labor_code_2015",
            source_type="labor_code",
            article_ref="LC-RK Art. 113",
            effective_date="2025-01-01",
            topic_name=TrilingualText(
                en="Wage Payment Currency, Schedule & Late Penalty",
                ru="Порядок, сроки выплаты заработной платы и пеня",
                kz="Жалақы төлеу тәртібі, мерзімі және кешіктіру өсімпұлы",
            ),
            core_norm=TrilingualText(
                en=(
                    "Article 113 requires wages to be paid in national currency (KZT) at least "
                    "once per month, no later than the first decade (10th day) of the following "
                    "month."
                ),
                ru=(
                    "Статья 113 Трудового кодекса РК устанавливает выплату заработной платы в "
                    "тенге не реже одного раза в месяц не позже первой декады (10-го числа) "
                    "следующего месяца."
                ),
                kz=(
                    "Еңбек кодексінің 113-бабы жалақыны ұлттық валютада (теңгемен) айына кемінде "
                    "бір рет, келесі айдың бірінші онкүндігінен (10-күнінен) кешіктірмей төлеуді "
                    "талап етеді."
                ),
            ),
            eligibility=TrilingualText(
                en=(
                    "Protects all salaried, hourly, piece-rate, remote, and part-time employees "
                    "working under employment contracts in Kazakhstan."
                ),
                ru=(
                    "Защищает всех работников на окладной, почасовой, сдельной и дистанционной "
                    "системе оплаты труда в Республике Казахстан."
                ),
                kz=(
                    "Қазақстан Республикасында лауазымдық, сағаттық, кесімді және қашықтан еңбек "
                    "ақы жүйесінде жұмыс істейтін барлық қызметкерлерді қорғайды."
                ),
            ),
            documents_channel=TrilingualText(
                en=(
                    "Employers must provide monthly itemized payslips (paper or electronic) "
                    "detailing "
                    "gross earnings, deductions, pension/social contributions, and net bank payout."
                ),
                ru=(
                    "Работодатель обязан ежемесячно выдавать расчетный листок (бумажный или "
                    "электронный) с детализацией начислений, удержаний и суммы к выплате."
                ),
                kz=(
                    "Жұмыс беруші ай сайын есептелген жалақы, ұсталымдар және қолға берілетін "
                    "сома көрсетілген есеп айырысу парағын (қағаз не электрондық) беруге міндетті."
                ),
            ),
            deadlines_sla=TrilingualText(
                en=(
                    "If the contractual payday falls on a weekend or public holiday, wages must "
                    "be disbursed on the preceding working day."
                ),
                ru=(
                    "При совпадении дня выплаты зарплаты с выходным или праздничным днем выплата "
                    "производится накануне них в последний рабочий день."
                ),
                kz=(
                    "Жалақы төлеу күні демалыс немесе мереке күніне сәйкес келген жағдайда төлем "
                    "олардың қарсаңындағы жұмыс күні жүргізіледі."
                ),
            ),
            guarantees_terms=TrilingualText(
                en=(
                    "For late wage payment caused by the employer, statutory daily penalty "
                    "interest "
                    "is calculated at 1.25 times the National Bank of Kazakhstan base rate."
                ),
                ru=(
                    "За задержку выплаты зарплаты по вине работодателя начисляется пеня в размере "
                    "1.25-кратной базовой ставки Национального Банка РК за каждый день просрочки."
                ),
                kz=(
                    "Жұмыс берушінің кінәсінен жалақы кешіктірілген әрбір күн үшін ҚР Ұлттық "
                    "Банкінің базалық мөлшерлемесінің 1.25 еселенген мөлшерінде өсімпұл төленеді."
                ),
            ),
            obligations_limits=TrilingualText(
                en=(
                    "Total monthly deductions from an employee's salary cannot exceed 50 percent "
                    "of the amount payable, and unauthorized deductions without written consent "
                    "are prohibited."
                ),
                ru=(
                    "Общий размер ежемесячных удержаний из зарплаты не может превышать 50 "
                    "процентов "
                    "причитающейся суммы; произвольные удержания без согласия работника запрещены."
                ),
                kz=(
                    "Жалақыдан ай сайынғы ұсталымдардың жалпы мөлшері төленуге тиісті соманың "
                    "50 пайызынан аспауы тиіс; қызметкердің келісімінсіз ұстап қалуға тыйым "
                    "салынады."
                ),
            ),
            exceptions_special=TrilingualText(
                en=(
                    "Deductions via court writ (such as alimony or court-ordered damages) follow "
                    "enforcement-proceedings ceilings while preserving mandatory statutory "
                    "minimums."
                ),
                ru=(
                    "Удержания по исполнительным листам (алименты, судебные решения) "
                    "осуществляются "
                    "в пределах законодательства об исполнительном производстве."
                ),
                kz=(
                    "Атқарушылық парақтар (алименттер, сот шешімдері) бойынша ұсталымдар "
                    "атқарушылық іс жүргізу туралы заңнама шегінде жүргізіледі."
                ),
            ),
            disputes_compliance=TrilingualText(
                en=(
                    "Employees may file wage-arrears claims within 1 year; repeated non-payment "
                    "triggers state labor inspection fines and potential executive liability."
                ),
                ru=(
                    "Иски о взыскании невыплаченной зарплаты подаются в течение 1 года; повторная "
                    "невыплата влечет штрафы инспекции труда и ответственность руководителя."
                ),
                kz=(
                    "Төленбеген жалақыны өндіру талаптары 1 жыл ішінде беріледі; қайталама "
                    "төлемеу еңбек инспекциясының айыппұлына және басшының жауапкершілігіне "
                    "әкеледі."
                ),
            ),
        ),
        TopicSpec(
            slug="lc76_night_work",
            doc_id="kz_labor_code_2015",
            source_type="labor_code",
            article_ref="LC-RK Art. 76",
            effective_date="2025-01-01",
            topic_name=TrilingualText(
                en="Night Shift Hours & Premium Compensation",
                ru="Работа в ночное время и доплата за ночные часы",
                kz="Түнгі уақыттағы жұмыс және қосымша ақы",
            ),
            core_norm=TrilingualText(
                en=(
                    "Article 76 defines night work as labor performed between 22:00 and 06:00 "
                    "local time, requiring enhanced pay and medical safeguards."
                ),
                ru=(
                    "Статья 76 Трудового кодекса РК определяет ночное время как период с 22:00 "
                    "до 06:00 с обязательной повышенной оплатой и медицинскими ограничениями."
                ),
                kz=(
                    "Еңбек кодексінің 76-бабы түнгі уақытты сағат 22:00-ден 06:00-ге дейінгі "
                    "кезең деп белгілейді және жоғарылатылған ақы мен медициналық қорғауды талап "
                    "етеді."
                ),
            ),
            eligibility=TrilingualText(
                en=(
                    "Applies to continuous-operation plants, 24/7 IT support, healthcare, "
                    "logistics, and hospitality staff working any shift overlapping 22:00-06:00."
                ),
                ru=(
                    "Применяется на непрерывных производствах, в круглосуточной ИТ-поддержке, "
                    "медицине, логистике и сфере услуг при сменах в интервале 22:00–06:00."
                ),
                kz=(
                    "Үздіксіз өндірістерде, тәулік бойғы IT-қолдауда, медицинада, логистикада "
                    "және 22:00–06:00 аралығына түсетін барлық ауысымдарда қолданылады."
                ),
            ),
            documents_channel=TrilingualText(
                en=(
                    "Night hours must be separately logged in shift rosters and monthly payroll "
                    "timesheets so the 1.5x night multiplier is transparently calculated."
                ),
                ru=(
                    "Ночные часы учитываются отдельной графой в графиках сменности и табеле "
                    "учета рабочего времени для корректного расчета доплаты 1.5x."
                ),
                kz=(
                    "Түнгі сағаттар 1.5x коэффициентін ашық есептеу үшін ауысым кестелерінде "
                    "және табельде бөлек бағанмен есепке алынады."
                ),
            ),
            deadlines_sla=TrilingualText(
                en=(
                    "Shift schedules incorporating night work must be communicated to employees "
                    "no later than 10 calendar days before taking effect."
                ),
                ru=(
                    "Графики сменности с ночными часами доводятся до сведения работников не "
                    "позднее чем за 10 календарных дней до введения в действие."
                ),
                kz=(
                    "Түнгі уақытты қамтитын ауысым кестелері қолданысқа енгізілгенге дейін "
                    "кемінде 10 күнтізбелік күн бұрын қызметкерлерге хабарланады."
                ),
            ),
            guarantees_terms=TrilingualText(
                en=(
                    "Under Article 110, every hour worked between 22:00 and 06:00 is paid at "
                    "no less than 1.5 times the employee's daily or hourly base rate."
                ),
                ru=(
                    "По статье 110 каждый час работы в период с 22:00 до 06:00 оплачивается в "
                    "повышенном размере — не ниже 1.5 от дневной или часовой тарифной ставки."
                ),
                kz=(
                    "110-бапқа сәйкес 22:00-ден 06:00-ге дейін жұмыс істелген әрбір сағат күндік "
                    "немесе сағаттық мөлшерлеменің кемінде 1.5 есе мөлшерінде төленеді."
                ),
            ),
            obligations_limits=TrilingualText(
                en=(
                    "Employers must ensure safe night working conditions and provide periodic "
                    "occupational health screenings where required by industry standards."
                ),
                ru=(
                    "Работодатель обязан обеспечивать безопасные условия труда в ночное время и "
                    "проводить периодические медосмотры согласно отраслевым требованиям."
                ),
                kz=(
                    "Жұмыс беруші түнгі уақытта қауіпсіз еңбек жағдайларын қамтамасыз етуге және "
                    "салалық талаптарға сай мерзімді медициналық тексерулер өткізуге міндетті."
                ),
            ),
            exceptions_special=TrilingualText(
                en=(
                    "Minors under 18 and pregnant women are barred from night shifts; women with "
                    "children under 7 and persons with disabilities may work nights only with "
                    "written consent and medical clearance."
                ),
                ru=(
                    "Несовершеннолетние и беременные не допускаются к ночным сменам; женщины с "
                    "детьми до 7 лет и лица с инвалидностью — только с письменного согласия и "
                    "медзаключения."
                ),
                kz=(
                    "Кәмелетке толмағандар мен жүкті әйелдер түнгі жұмысқа жіберілмейді; 7 жасқа "
                    "дейінгі баласы бар әйелдер мен мүгедектігі бар адамдар тек жазбаша келісіммен "
                    "және дәрігер рұқсатымен тартылады."
                ),
            ),
            disputes_compliance=TrilingualText(
                en=(
                    "If night work overlaps with a public holiday, both night and holiday premiums "
                    "must be accounted for separately; underpayments are enforceable via labor "
                    "inspection."
                ),
                ru=(
                    "При совпадении ночной смены с праздничным днем доплата начисляется отдельно "
                    "за ночные и праздничные часы; недоплата взыскивается через инспекцию труда."
                ),
                kz=(
                    "Түнгі ауысым мереке күнімен сәйкес келсе, түнгі және мерекелік үстемақылар "
                    "бөлек есептеледі; төленбеген сома еңбек инспекциясы арқылы өндіріледі."
                ),
            ),
        ),
        TopicSpec(
            slug="lc108_holiday_pay",
            doc_id="kz_labor_code_2015",
            source_type="labor_code",
            article_ref="LC-RK Art. 109",
            effective_date="2025-01-01",
            topic_name=TrilingualText(
                en="Weekend & Public Holiday Work Compensation",
                ru="Оплата работы в выходные и праздничные дни",
                kz="Демалыс және мереке күндеріндегі жұмыс ақысы",
            ),
            core_norm=TrilingualText(
                en=(
                    "Article 109 mandates that work performed on statutory public holidays or "
                    "rest days be paid at no less than 1.5 times the employee's daily or hourly "
                    "rate."
                ),
                ru=(
                    "Статья 109 Трудового кодекса РК устанавливает оплату работы в выходные и "
                    "праздничные дни в размере не ниже 1.5 от дневной или часовой ставки работника."
                ),
                kz=(
                    "Еңбек кодексінің 109-бабы демалыс және мереке күндеріндегі жұмысқа "
                    "қызметкердің күндік немесе сағаттық мөлшерлемесінің кемінде 1.5 есе "
                    "мөлшерінде ақы төлеуді белгілейді."
                ),
            ),
            eligibility=TrilingualText(
                en=(
                    "Covers employees called in on weekly rest days or national/state holidays "
                    "outside continuous shift rotations, requiring prior written consent."
                ),
                ru=(
                    "Охватывает работников, привлекаемых в еженедельные выходные или официальные "
                    "праздничные дни с их предварительного письменного согласия."
                ),
                kz=(
                    "Апта сайынғы демалыс немесе ресми мереке күндері алдын ала жазбаша "
                    "келісімімен жұмысқа тартылған қызметкерлерге қолданылады."
                ),
            ),
            documents_channel=TrilingualText(
                en=(
                    "Requires an employer's written act referencing the employee's signed consent "
                    "and indicating whether the employee chose 1.5x pay or a compensatory rest day."
                ),
                ru=(
                    "Оформляется письменным приказом с приложением согласия работника и выбором "
                    "формы компенсации: повышенная оплата 1.5x либо другой день отдыха."
                ),
                kz=(
                    "Қызметкердің жазбаша келісімі және өтеу түрін (1.5x төлем немесе басқа "
                    "демалыс күні) таңдауы тіркелген бұйрықпен ресімделеді."
                ),
            ),
            deadlines_sla=TrilingualText(
                en=(
                    "Holiday and weekend premiums must be paid together with regular monthly "
                    "payroll no later than the 10th day of the following month."
                ),
                ru=(
                    "Повышенная оплата за выходные и праздничные дни выплачивается вместе с "
                    "очередной зарплатой не позднее 10-го числа следующего месяца."
                ),
                kz=(
                    "Демалыс және мереке күндерінің жоғарылатылған ақысы кезекті жалақымен бірге "
                    "келесі айдың 10-күнінен кешіктірмей төленеді."
                ),
            ),
            guarantees_terms=TrilingualText(
                en=(
                    "At the employee's option, holiday/weekend work may be compensated with "
                    "another "
                    "paid day off plus single-rate payment for the worked holiday hours."
                ),
                ru=(
                    "По желанию работника работа в выходной или праздничный день может "
                    "компенсироваться другим днем отдыха с оплатой отработанного дня в одинарном "
                    "размере."
                ),
                kz=(
                    "Қызметкердің қалауы бойынша демалыс не мереке күнгі жұмыс басқа демалыс "
                    "күнімен және жұмыс істелген күнді бір есе мөлшерде төлеумен өтелуі мүмкін."
                ),
            ),
            obligations_limits=TrilingualText(
                en=(
                    "Employer cannot unilaterally force a compensatory day off instead of 1.5x "
                    "pay, nor require unpaid weekend work under informal manager requests."
                ),
                ru=(
                    "Работодатель не вправе в одностороннем порядке заменять доплату 1.5x "
                    "отгулом или требовать неоплачиваемого выхода в выходной."
                ),
                kz=(
                    "Жұмыс беруші 1.5x төлемді біржақты түрде демалыс күнімен ауыстыруға немесе "
                    "демалыс күні ақысыз жұмысқа шақыруға құқылы емес."
                ),
            ),
            exceptions_special=TrilingualText(
                en=(
                    "Emergency prevention of accidents, utility outages, or natural disasters "
                    "allows weekend call-in without prior written consent, while still requiring "
                    "1.5x pay."
                ),
                ru=(
                    "Предотвращение аварий, стихийных бедствий и ЧС допускает привлечение в "
                    "выходные без предварительного согласия, но с обязательной оплатой 1.5x."
                ),
                kz=(
                    "Апаттарды, дүлей зілзалаларды және ТЖ салдарын болдырмау кезінде алдын ала "
                    "келісімсіз тартуға рұқсат етіледі, бірақ 1.5x ақы міндетті түрде төленеді."
                ),
            ),
            disputes_compliance=TrilingualText(
                en=(
                    "Uncompensated weekend/holiday duty can be evidenced via badge logs, git/email "
                    "timestamps, or shift orders before the conciliation commission."
                ),
                ru=(
                    "Неоплаченная работа в выходные доказывается пропусками, электронными логами "
                    "и приказами в согласительной комиссии или инспекции труда."
                ),
                kz=(
                    "Төленбеген демалыс күнгі жұмыс өткізу жүйесінің деректерімен, электрондық "
                    "логтармен және бұйрықтармен келісім комиссиясында дәлелденеді."
                ),
            ),
        ),
        TopicSpec(
            slug="lc64_disciplinary",
            doc_id="kz_labor_code_2015",
            source_type="labor_code",
            article_ref="LC-RK Art. 64",
            effective_date="2025-01-01",
            topic_name=TrilingualText(
                en="Disciplinary Sanctions & Procedural Safeguards",
                ru="Дисциплинарные взыскания и порядок их применения",
                kz="Тәртіптік жазалар және оларды қолдану тәртібі",
            ),
            core_norm=TrilingualText(
                en=(
                    "Article 64 permits four exhaustive disciplinary sanctions: remark "
                    "(замечание), "
                    "reprimand (выговор), strict reprimand (строгий выговор), and termination on "
                    "statutory grounds."
                ),
                ru=(
                    "Статья 64 Трудового кодекса РК допускает четыре вида взысканий: замечание, "
                    "выговор, строгий выговор и расторжение договора по предусмотренным основаниям."
                ),
                kz=(
                    "Еңбек кодексінің 64-бабы төрт тәртіптік жаза түрін бекітеді: ескерту, "
                    "сөгіс, қатаң сөгіс және заңда көзделген негіздер бойынша еңбек шартын бұзу."
                ),
            ),
            eligibility=TrilingualText(
                en=(
                    "Applies to any employee who commits a documented breach of labor duties; "
                    "only one disciplinary sanction may be imposed per single misconduct event."
                ),
                ru=(
                    "Применяется к работникам за документально подтвержденный дисциплинарный "
                    "проступок; за одно нарушение допускается только одно взыскание."
                ),
                kz=(
                    "Еңбек міндеттерін құжатпен дәлелденген түрде бұзған қызметкерлерге "
                    "қолданылады; бір теріс қылық үшін тек бір ғана тәртіптік жаза салынады."
                ),
            ),
            documents_channel=TrilingualText(
                en=(
                    "Before issuing a sanction order, the employer MUST request a written "
                    "explanation from the employee and give at least 2 working days to submit it."
                ),
                ru=(
                    "До издания приказа работодатель обязан истребовать у работника письменное "
                    "объяснение, предоставив не менее 2 рабочих дней; при отказе составляется акт."
                ),
                kz=(
                    "Жаза қолдану бұйрығын шығармас бұрын жұмыс беруші қызметкерден жазбаша "
                    "түсініктеме талап етіп, кемінде 2 жұмыс күнін беруі тиіс; бас тартса акт "
                    "жасалады."
                ),
            ),
            deadlines_sla=TrilingualText(
                en=(
                    "A disciplinary sanction must be imposed within 1 month of discovering the "
                    "misconduct and no later than 6 months after the date it occurred."
                ),
                ru=(
                    "Взыскание налагается не позднее 1 месяца со дня обнаружения проступка и не "
                    "позднее 6 месяцев со дня его совершения."
                ),
                kz=(
                    "Тәртіптік жаза теріс қылық анықталған күннен бастап 1 айдан кешіктірмей "
                    "және жасалған күннен бастап 6 айдан асырмай қолданылуы тиіс."
                ),
            ),
            guarantees_terms=TrilingualText(
                en=(
                    "A disciplinary sanction expires automatically after 6 months unless lifted "
                    "earlier by the employer; monetary fines on employees are strictly illegal."
                ),
                ru=(
                    "Срок действия дисциплинарного взыскания составляет 6 месяцев и может быть "
                    "снят досрочно; денежные штрафы за опоздания или ошибки запрещены."
                ),
                kz=(
                    "Тәртіптік жазаның қолданылу мерзімі 6 айды құрайды және мерзімінен бұрын "
                    "алынуы мүмкін; қызметкерлерге ақшалай айыппұл салуға заңмен тыйым салынған."
                ),
            ),
            obligations_limits=TrilingualText(
                en=(
                    "Sanctions cannot be issued while the employee is on sick leave, annual leave, "
                    "or business trip; the sanction order must be delivered against signature "
                    "within 3 working days."
                ),
                ru=(
                    "Взыскание нельзя издавать в период больничного, отпуска или командировки; "
                    "приказ объявляется работнику под роспись в течение 3 рабочих дней."
                ),
                kz=(
                    "Қызметкер науқастанған, демалыста немесе іссапарда болған кезде жаза "
                    "қолданылмайды; бұйрық 3 жұмыс күні ішінде қол қойғызып таныстырылады."
                ),
            ),
            exceptions_special=TrilingualText(
                en=(
                    "For misconduct uncovered by an official financial audit, the outer statutory "
                    "window extends from 6 months to 1 year from the date of commission."
                ),
                ru=(
                    "По нарушениям, выявленным по результатам ревизии или проверки финансово-"
                    "хозяйственной деятельности, предельный срок увеличивается до 1 года."
                ),
                kz=(
                    "Қаржы-шаруашылық қызметін тексеру немесе ревизия нәтижесінде анықталған "
                    "бұзушылықтар бойынша шекті мерзім 1 жылға дейін ұзарады."
                ),
            ),
            disputes_compliance=TrilingualText(
                en=(
                    "Skipping the 2-working-day written explanation step renders the sanction "
                    "procedurally invalid and easily overturned by the conciliation commission or "
                    "court."
                ),
                ru=(
                    "Нарушение требования о запросе письменного объяснения за 2 рабочих дня делает "
                    "взыскание недействительным и подлежащим отмене комиссией или судом."
                ),
                kz=(
                    "2 жұмыс күні ішінде жазбаша түсініктеме сұрау рәсімін бұзу тәртіптік жазаны "
                    "жарамсыз етеді және комиссия не сот арқылы күшін жоюға негіз болады."
                ),
            ),
        ),
        TopicSpec(
            slug="lc135_rotational_work",
            doc_id="kz_labor_code_2015",
            source_type="labor_code",
            article_ref="LC-RK Art. 135",
            effective_date="2025-01-01",
            topic_name=TrilingualText(
                en="Rotational / Camp Shift (Vakhta) Work Rules",
                ru="Вахтовый метод работы и продолжительность вахты",
                kz="Вахталық әдіспен жұмыс істеу тәртібі",
            ),
            core_norm=TrilingualText(
                en=(
                    "Article 135 regulates rotational camp work (вахтовый метод) performed away "
                    "from permanent residence, capping a standard rotation at 15 calendar days."
                ),
                ru=(
                    "Статья 135 Трудового кодекса РК регулирует вахтовый метод работы вне места "
                    "постоянного проживания с базовой продолжительностью вахты не более 15 "
                    "календарных дней."
                ),
                kz=(
                    "Еңбек кодексінің 135-бабы тұрақты тұрғылықты жерінен тыс вахталық жұмысты "
                    "реттейді және стандартты вахта ұзақтығын 15 күнтізбелік күнмен шектейді."
                ),
            ),
            eligibility=TrilingualText(
                en=(
                    "Common in oil & gas, mining, construction, and remote infrastructure sites; "
                    "requires pre-shift medical clearance and summarized working-time accounting."
                ),
                ru=(
                    "Применяется в нефтегазовой, горнодобывающей и строительной отраслях при "
                    "наличии медосмотра и суммированного учета рабочего времени."
                ),
                kz=(
                    "Мұнай-газ, тау-кен және құрылыс салаларында медициналық тексеру және жұмыс "
                    "уақытын жиынтық есепке алу шартымен қолданылады."
                ),
            ),
            documents_channel=TrilingualText(
                en=(
                    "Rotation schedules, camp living rules, and travel-day compensation are fixed "
                    "in the rotational work regulation approved by the employer after union "
                    "consultation."
                ),
                ru=(
                    "Графики вахт, порядок доставки и проживания закрепляются в положении о "
                    "вахтовом методе и доводятся до работников не позднее чем за 30 дней."
                ),
                kz=(
                    "Вахта кестелері, жеткізу және тұру шарттары вахталық әдіс туралы ережеде "
                    "бекітіліп, қызметкерлерге кемінде 30 күн бұрын хабарланады."
                ),
            ),
            deadlines_sla=TrilingualText(
                en=(
                    "With the employee's written consent, a rotation may be extended up to 30 "
                    "calendar days in accordance with labor and collective agreements."
                ),
                ru=(
                    "С письменного согласия работника продолжительность вахты может быть "
                    "увеличена до 30 календарных дней в соответствии с трудовым и коллективным "
                    "договорами."
                ),
                kz=(
                    "Қызметкердің жазбаша келісімімен еңбек және ұжымдық шарттарға сәйкес "
                    "вахта ұзақтығы 30 күнтізбелік күнге дейін ұзартылуы мүмкін."
                ),
            ),
            guarantees_terms=TrilingualText(
                en=(
                    "Employer must provide camp accommodation, organize transport from the "
                    "assembly point to the site, and fund safe camp dining conditions."
                ),
                ru=(
                    "Работодатель обязан обеспечить жилье в вахтовом поселке, доставку от пункта "
                    "сбора до объекта и условия для безопасного питания и отдыха."
                ),
                kz=(
                    "Жұмыс беруші вахталық кентте тұрғын үймен, жиналу пунктінен объектіге дейін "
                    "көлікпен жеткізумен және тамақтану-демалу жағдайларымен қамтамасыз етуге "
                    "міндетті."
                ),
            ),
            obligations_limits=TrilingualText(
                en=(
                    "Rest days between rotations must balance accumulated shift hours within the "
                    "quarterly or annual accounting period so average weekly hours respect "
                    "statutory norms."
                ),
                ru=(
                    "Межвахтовый отдых должен компенсировать переработку в пределах учетного "
                    "периода (квартал/год) с соблюдением нормативного баланса часов."
                ),
                kz=(
                    "Вахтааралық демалыс есептік кезең (тоқсан/жыл) ішіндегі сағаттар балансын "
                    "заңнамалық нормаларға сәйкес өтеуі тиіс."
                ),
            ),
            exceptions_special=TrilingualText(
                en=(
                    "Minors under 18, pregnant women (12+ weeks), and employees with Group 1 "
                    "disabilities are strictly prohibited from rotational camp assignments."
                ),
                ru=(
                    "К вахтовым работам не допускаются лица младше 18 лет, беременные женщины "
                    "со сроком от 12 недель и лица с инвалидностью первой группы."
                ),
                kz=(
                    "18 жасқа толмағандар, жүктілігі 12 аптадан асқан әйелдер және 1-топтағы "
                    "мүгедектігі бар адамдар вахталық жұмыстарға жіберілмейді."
                ),
            ),
            disputes_compliance=TrilingualText(
                en=(
                    "Violations of camp living standards or uncompensated rotation extensions are "
                    "audited by regional labor inspectorates with mandatory corrective orders."
                ),
                ru=(
                    "Нарушения условий проживания в вахтовых поселках или неоплаченные продления "
                    "вахты проверяются региональной инспекцией труда."
                ),
                kz=(
                    "Вахталық кенттердегі тұрмыс талаптарын бұзу немесе вахтаны ақысыз ұзарту "
                    "өңірлік еңбек инспекциясымен тексеріледі."
                ),
            ),
        ),
        TopicSpec(
            slug="lc159_disputes",
            doc_id="kz_labor_code_2015",
            source_type="labor_code",
            article_ref="LC-RK Art. 159",
            effective_date="2025-01-01",
            topic_name=TrilingualText(
                en="Individual Labor Dispute Conciliation Commission",
                ru="Согласительная комиссия по индивидуальным трудовым спорам",
                kz="Жеке еңбек даулары жөніндегі келісім комиссиясы",
            ),
            core_norm=TrilingualText(
                en=(
                    "Article 159 makes the workplace conciliation commission a mandatory pre-court "
                    "body formed on a parity basis by employer and employee representatives."
                ),
                ru=(
                    "Статья 159 Трудового кодекса РК устанавливает согласительную комиссию как "
                    "обязательный досудебный орган, создаваемый на паритетных началах "
                    "работодателем и работниками."
                ),
                kz=(
                    "Еңбек кодексінің 159-бабы келісім комиссиясын жұмыс беруші мен қызметкерлер "
                    "өкілдерінен тепе-тең негізде құрылатын міндетті сотқа дейінгі орган ретінде "
                    "бекітеді."
                ),
            ),
            eligibility=TrilingualText(
                en=(
                    "Mandatory for all organizations except micro-enterprises, non-profit entities "
                    "with fewer than 15 employees, domestic workers, and executive-body members."
                ),
                ru=(
                    "Обязательна для всех организаций, кроме субъектов микропредпринимательства, "
                    "НКО до 15 человек, домашних работников и членов исполнительного органа."
                ),
                kz=(
                    "Микрокәсіпкерлік субъектілерінен, 15 адамға дейінгі КЕҰ-дан, үй "
                    "қызметкерлерінен және атқарушы орган мүшелерінен басқа барлық ұйымдар үшін "
                    "міндетті."
                ),
            ),
            documents_channel=TrilingualText(
                en=(
                    "Employee submits a written application registered on the date of filing; "
                    "the commission issues a binding written decision with copies to both parties."
                ),
                ru=(
                    "Работник подает письменное заявление с регистрацией в день поступления; "
                    "комиссия выносит обязательное письменное решение с вручением копий сторонам."
                ),
                kz=(
                    "Қызметкер келіп түскен күні тіркелетін жазбаша өтініш береді; комиссия "
                    "тараптарға көшірмелері берілетін міндетті жазбаша шешім шығарады."
                ),
            ),
            deadlines_sla=TrilingualText(
                en=(
                    "The conciliation commission must consider the dispute and issue a decision "
                    "within 15 working days from the date the application is registered."
                ),
                ru=(
                    "Согласительная комиссия обязана рассмотреть спор и принять решение в течение "
                    "15 рабочих дней со дня регистрации заявления."
                ),
                kz=(
                    "Келісім комиссиясы өтініш тіркелген күннен бастап 15 жұмыс күні ішінде "
                    "дауды қарап, шешім қабылдауға міндетті."
                ),
            ),
            guarantees_terms=TrilingualText(
                en=(
                    "Commission members undergo annual Labor Code training funded by the employer "
                    "and are protected from retaliation for independent voting."
                ),
                ru=(
                    "Члены комиссии проходят ежегодное обучение основам трудового законодательства "
                    "за счет работодателя и защищены от давления."
                ),
                kz=(
                    "Комиссия мүшелері жұмыс беруші есебінен еңбек заңнамасы бойынша жыл сайынғы "
                    "оқудан өтеді және тәуелсіз шешім қабылдауда қорғалады."
                ),
            ),
            obligations_limits=TrilingualText(
                en=(
                    "Commission decisions are binding on both employer and employee within the "
                    "specified execution deadline, except for reinstatement which takes effect "
                    "immediately."
                ),
                ru=(
                    "Решение согласительной комиссии обязательно к исполнению в установленный "
                    "срок, "
                    "а решение о восстановлении на работе исполняется немедленно."
                ),
                kz=(
                    "Келісім комиссиясының шешімі белгіленген мерзімде орындалуға міндетті, ал "
                    "жұмысқа қайта орналастыру туралы шешім дереу орындалады."
                ),
            ),
            exceptions_special=TrilingualText(
                en=(
                    "Under Article 160, limitation periods are 1 month for reinstatement disputes "
                    "(from receiving the termination order) and 1 year for all other labor claims."
                ),
                ru=(
                    "По статье 160 сроки обращения составляют 1 месяц по спорам о восстановлении "
                    "на работе и 1 год по всем остальным трудовым требованиям."
                ),
                kz=(
                    "160-бап бойынша жұмысқа қайта орналасу дауларына жүгіну мерзімі 1 айды, "
                    "ал қалған барлық еңбек даулары бойынша 1 жылды құрайды."
                ),
            ),
            disputes_compliance=TrilingualText(
                en=(
                    "If the commission fails to resolve the dispute within 15 working days or "
                    "either party disagrees, the claim proceeds to civil court within 2 months."
                ),
                ru=(
                    "При неразрешении спора за 15 рабочих дней или несогласии с решением любая "
                    "сторона вправе обратиться в суд в течение 2 месяцев."
                ),
                kz=(
                    "Дау 15 жұмыс күні ішінде шешілмесе немесе шешіммен келіспеген жағдайда "
                    "кез келген тарап 2 ай ішінде сотқа жүгінуге құқылы."
                ),
            ),
        ),
        TopicSpec(
            slug="lc30_contract_term",
            doc_id="kz_labor_code_2015",
            source_type="labor_code",
            article_ref="LC-RK Art. 30",
            effective_date="2025-01-01",
            topic_name=TrilingualText(
                en="Employment Contract Term & Conversion to Indefinite",
                ru="Срок трудового договора и переход в бессрочный",
                kz="Еңбек шартының мерзімі және мерзімсіз түрге ауысуы",
            ),
            core_norm=TrilingualText(
                en=(
                    "Article 30 allows employment contracts to be concluded for an indefinite term "
                    "or a fixed term of at least 1 year (except specific short-term tasks or "
                    "seasonal roles)."
                ),
                ru=(
                    "Статья 30 Трудового кодекса РК предусматривает заключение договора на "
                    "неопределенный срок либо на определенный срок не менее 1 года (кроме сезонных "
                    "и проектных работ)."
                ),
                kz=(
                    "Еңбек кодексінің 30-бабы еңбек шартын белгіленбеген мерзімге немесе кемінде "
                    "1 жылдық белгілі мерзімге (маусымдық және жобалық жұмыстардан басқа) жасауды "
                    "көздейді."
                ),
            ),
            eligibility=TrilingualText(
                en=(
                    "Applies to all written labor contracts executed in Kazakhstan and registered "
                    "by the employer in the Unified Employment Contract Accounting System (ЕСУТД)."
                ),
                ru=(
                    "Применяется ко всем письменным трудовым договорам в РК с обязательной "
                    "регистрацией работодателем в ЕСУТД (enbek.kz)."
                ),
                kz=(
                    "ҚР-да жасалатын және жұмыс беруші ЕШБЖ-да (enbek.kz) міндетті түрде тіркейтін "
                    "барлық жазбаша еңбек шарттарына қолданылады."
                ),
            ),
            documents_channel=TrilingualText(
                en=(
                    "Executed in two signed copies (paper or EDS via hr.enbek.kz) specifying "
                    "start date, term, workplace, job duties, salary, and work/rest schedule."
                ),
                ru=(
                    "Подписывается в двух экземплярах (бумажно или через ЭЦП на hr.enbek.kz) с "
                    "указанием срока, должности, места работы, оплаты и режима труда."
                ),
                kz=(
                    "Мерзімі, лауазымы, жұмыс орны, жалақысы мен еңбек режимі көрсетіліп, екі "
                    "данада (қағаз немесе hr.enbek.kz порталында ЭЦҚ арқылы) қол қойылады."
                ),
            ),
            deadlines_sla=TrilingualText(
                en=(
                    "If a 1-year fixed-term contract is extended more than twice, or if the "
                    "employee continues working after expiry with neither party giving notice, "
                    "it automatically converts to an indefinite contract."
                ),
                ru=(
                    "При продлении срочного договора (от 1 года) более двух раз либо продолжении "
                    "работы после истечения срока договор автоматически становится бессрочным."
                ),
                kz=(
                    "1 жылдық мерзімді шарт екі реттен артық ұзартылса немесе мерзімі өткен соң "
                    "еңбек қатынастары жалғасса, шарт автоматты түрде белгіленбеген мерзімге "
                    "жасалған болып саналады."
                ),
            ),
            guarantees_terms=TrilingualText(
                en=(
                    "Fixed-term employees hold identical statutory benefits, minimum annual leave, "
                    "sick pay, and safety protections as indefinite-term employees."
                ),
                ru=(
                    "Работники на срочном договоре обладают равными правами на отпуск, оплату "
                    "больничного, социальные гарантии и охрану труда."
                ),
                kz=(
                    "Мерзімді шарттағы қызметкерлер еңбек демалысына, науқастық ақысына және "
                    "еңбек қауіпсіздігіне мерзімсіз қызметкерлермен тең құқылы."
                ),
            ),
            obligations_limits=TrilingualText(
                en=(
                    "Employers must register new contracts in ESUТD (enbek.kz) within 5 working "
                    "days of signing and cannot chain endless short-term contracts for permanent "
                    "roles."
                ),
                ru=(
                    "Работодатель обязан внести договор в ЕСУТД в течение 5 рабочих дней со дня "
                    "подписания и не вправе искусственно дробить бессрочную работу на короткие "
                    "сроки."
                ),
                kz=(
                    "Жұмыс беруші қол қойылған күннен бастап 5 жұмыс күні ішінде шартты ЕШБЖ-ға "
                    "енгізуге міндетті және тұрақты жұмысты қысқа мерзімдерге бөлшектеуге құқылы "
                    "емес."
                ),
            ),
            exceptions_special=TrilingualText(
                en=(
                    "Small businesses may conclude fixed-term contracts shorter than 1 year; "
                    "contracts replacing temporarily absent staff end on the day that employee "
                    "returns."
                ),
                ru=(
                    "Субъекты малого предпринимательства вправе заключать срочные договоры короче "
                    "1 года; договор на время замещения отсутствующего прекращается в день его "
                    "выхода."
                ),
                kz=(
                    "Шағын кәсіпкерлік субъектілері 1 жылдан қысқа мерзімді шарт жасай алады; "
                    "уақытша жоқ қызметкерді алмастыру шарты оның жұмысқа шыққан күні тоқтатылады."
                ),
            ),
            disputes_compliance=TrilingualText(
                en=(
                    "If a pregnant employee's fixed-term contract expires while she holds a "
                    "12-week medical certificate, the employer must extend the contract upon "
                    "request until childcare leave ends."
                ),
                ru=(
                    "Если срочный договор истекает в период беременности (справка от 12 недель), "
                    "работодатель обязан продлить его по заявлению работницы до окончания отпуска "
                    "по уходу за ребенком."
                ),
                kz=(
                    "Мерзімді шарт жүктілік кезеңінде (12 аптадан бастап анықтамамен) аяқталса, "
                    "жұмыс беруші өтініш бойынша оны бала күтімі демалысы аяқталғанға дейін "
                    "ұзартуға міндетті."
                ),
            ),
        ),
        TopicSpec(
            slug="lc127_business_trips",
            doc_id="kz_labor_code_2015",
            source_type="labor_code",
            article_ref="LC-RK Art. 127",
            effective_date="2025-01-01",
            topic_name=TrilingualText(
                en="Business Trip Guarantees & Expense Reimbursement",
                ru="Гарантии и компенсационные выплаты при командировках",
                kz="Іссапар кезіндегі кепілдіктер мен өтемақы төлемдері",
            ),
            core_norm=TrilingualText(
                en=(
                    "Article 127 guarantees employees sent on official business trips preservation "
                    "of job position and salary plus mandatory reimbursement of per diem, lodging, "
                    "and travel."
                ),
                ru=(
                    "Статья 127 Трудового кодекса РК гарантирует командированным работникам "
                    "сохранение должности и зарплаты, а также оплату суточных, проживания и "
                    "проезда."
                ),
                kz=(
                    "Еңбек кодексінің 127-бабы іссапарға жіберілген қызметкерлерге жұмыс орны "
                    "мен жалақысын сақтауды және тәуліктік, тұру, жол шығындарын өтеуді "
                    "кепілдендіреді."
                ),
            ),
            eligibility=TrilingualText(
                en=(
                    "Covers all employees directed by written employer order to perform work "
                    "assignments outside their permanent workplace inside Kazakhstan or abroad."
                ),
                ru=(
                    "Распространяется на всех работников, направленных приказом работодателя "
                    "для выполнения служебных поручений вне постоянного места работы в РК или за "
                    "рубежом."
                ),
                kz=(
                    "Жұмыс берушінің бұйрығымен тұрақты жұмыс орнынан тыс ҚР аумағында немесе "
                    "шетелде қызметтік тапсырма орындауға жіберілген барлық қызметкерлерге "
                    "қолданылады."
                ),
            ),
            documents_channel=TrilingualText(
                en=(
                    "Requires a formal business-trip order before departure and an expense report "
                    "with boarding passes, fiscal receipts, and hotel invoices after return."
                ),
                ru=(
                    "Оформляется приказом о командировании до отъезда и авансовым отчетом с "
                    "билетами, фискальными чеками и счетами гостиницы после возвращения."
                ),
                kz=(
                    "Жолға шығар алдында іссапар бұйрығымен, ал оралған соң билеттер, фискалдық "
                    "чектер мен қонақүй шоттары тіркелген аванстық есеппен ресімделеді."
                ),
            ),
            deadlines_sla=TrilingualText(
                en=(
                    "Travel advance covering per diem and tickets is disbursed prior to departure; "
                    "employees typically submit final expense reports within 3-5 working days of "
                    "return."
                ),
                ru=(
                    "Аванс на суточные и проезд выдается до выезда; авансовый отчет с документами "
                    "сдается в установленный регламентом срок (обычно 3–5 рабочих дней после "
                    "возвращения)."
                ),
                kz=(
                    "Тәуліктік және жол шығындарына арналған аванс жолға шығар алдында беріледі; "
                    "аванстық есеп оралғаннан кейін регламентке сай (әдетте 3–5 жұмыс күнінде) "
                    "тапсырылады."
                ),
            ),
            guarantees_terms=TrilingualText(
                en=(
                    "Per diem rates are set by internal company policy or collective agreement; "
                    "for domestic trips, per diem covers every calendar day including transit days."
                ),
                ru=(
                    "Размер суточных определяется актом работодателя или коллективным договором "
                    "и выплачивается за каждый календарный день командировки, включая время в пути."
                ),
                kz=(
                    "Тәуліктік төлем мөлшері жұмыс берушінің актісімен немесе ұжымдық шартпен "
                    "белгіленіп, жолдағы уақытты қоса алғанда іссапардың әрбір күнтізбелік күніне "
                    "төленеді."
                ),
            ),
            obligations_limits=TrilingualText(
                en=(
                    "Employers may not deduct legitimate trip expenses from employee wages or "
                    "refuse reimbursement of pre-approved hotel and transport receipts."
                ),
                ru=(
                    "Работодатель не вправе перекладывать согласованные командировочные расходы "
                    "на работника или отказывать в возмещении подтвержденных чеков."
                ),
                kz=(
                    "Жұмыс беруші келісілген іссапар шығындарын қызметкерге жүктеуге немесе "
                    "растайтын құжаттары бар шығындарды өтеуден бас тартуға құқылы емес."
                ),
            ),
            exceptions_special=TrilingualText(
                en=(
                    "Employees under 18, pregnant women, and persons with disabilities have the "
                    "right to decline business trips; parents of children under 3 may decline "
                    "unless consenting in writing."
                ),
                ru=(
                    "Работники младше 18 лет, беременные женщины и лица с инвалидностью вправе "
                    "отказаться от командировок; родители детей до 3 лет направляются только с "
                    "письменного согласия."
                ),
                kz=(
                    "18 жасқа толмағандар, жүкті әйелдер және мүгедектігі бар қызметкерлер "
                    "іссапардан бас тартуға құқылы; 3 жасқа дейінгі баласы бар ата-аналар тек "
                    "жазбаша келісіммен жіберіледі."
                ),
            ),
            disputes_compliance=TrilingualText(
                en=(
                    "Unreimbursed travel expenses or refusal to pay weekend work ordered during "
                    "a business trip may be claimed through the conciliation commission within 1 "
                    "year."
                ),
                ru=(
                    "Невозмещенные командировочные расходы и неоплаченная работа в выходные во "
                    "время поездки взыскиваются через согласительную комиссию в течение 1 года."
                ),
                kz=(
                    "Өтелмеген іссапар шығындары мен іссапардағы демалыс күнгі жұмыс ақысы "
                    "1 жыл ішінде келісім комиссиясы арқылы өндіріледі."
                ),
            ),
        ),
        TopicSpec(
            slug="lc181_workplace_safety",
            doc_id="kz_labor_code_2015",
            source_type="labor_code",
            article_ref="LC-RK Art. 181",
            effective_date="2025-01-01",
            topic_name=TrilingualText(
                en="Occupational Safety, PPE & Workplace Accident Reporting",
                ru="Охрана труда, СИЗ и расследование несчастных случаев",
                kz="Еңбек қауіпсіздігі, ЖҚҚ және жазатайым оқиғаларды тергеу",
            ),
            core_norm=TrilingualText(
                en=(
                    "Articles 181-186 obligate employers to maintain safe workplaces, supply "
                    "personal protective equipment (PPE) free of charge, and insure staff against "
                    "work accidents."
                ),
                ru=(
                    "Статьи 181–186 Трудового кодекса РК обязывают работодателя обеспечивать "
                    "безопасные условия труда, бесплатно выдавать СИЗ и страховать работников от "
                    "несчастных случаев."
                ),
                kz=(
                    "Еңбек кодексінің 181–186-баптары жұмыс берушіні қауіпсіз еңбек жағдайларын "
                    "жасауға, жеке қорғану құралдарын (ЖҚҚ) тегін беруге және қызметкерлерді "
                    "міндетті сақтандыруға міндеттейді."
                ),
            ),
            eligibility=TrilingualText(
                en=(
                    "Every employee has the statutory right to refuse work posing an immediate "
                    "threat to life or health without losing wages or facing disciplinary action."
                ),
                ru=(
                    "Каждый работник имеет право отказаться от выполнения работы при угрозе "
                    "жизни и здоровью без потери зарплаты и без дисциплинарных санкций."
                ),
                kz=(
                    "Әрбір қызметкер өмірі мен денсаулығына тікелей қауіп төнген жағдайда "
                    "жалақысын жоғалтпай және тәртіптік жазасыз жұмыстан бас тартуға құқылы."
                ),
            ),
            documents_channel=TrilingualText(
                en=(
                    "Requires signed safety-briefing logs, PPE issuance cards, mandatory accident "
                    "insurance policy, and Form N-1 accident investigation reports."
                ),
                ru=(
                    "Ведутся журналы инструктажей по технике безопасности, карточки выдачи СИЗ, "
                    "договор обязательного страхования и акты о несчастном случае формы Н-1."
                ),
                kz=(
                    "Қауіпсіздік техникасы бойынша нұсқама журналдары, ЖҚҚ беру карточкалары, "
                    "міндетті сақтандыру шарты және Н-1 нысанындағы жазатайым оқиға актілері "
                    "жүргізіледі."
                ),
            ),
            deadlines_sla=TrilingualText(
                en=(
                    "Employers must notify the State Labor Inspectorate within 24 hours of any "
                    "workplace accident, and immediately for severe, fatal, or group incidents."
                ),
                ru=(
                    "Работодатель обязан сообщить в Государственную инспекцию труда в течение "
                    "24 часов о каждом несчастном случае, а при тяжелом или групповом — "
                    "незамедлительно."
                ),
                kz=(
                    "Жұмыс беруші кез келген өндірістік жазатайым оқиға туралы 24 сағат ішінде, "
                    "ал ауыр, өліммен аяқталған немесе топтық оқиға туралы дереу Мемлекеттік еңбек "
                    "инспекциясына хабарлауы тиіс."
                ),
            ),
            guarantees_terms=TrilingualText(
                en=(
                    "Workplace injury victims receive 100 percent average-salary sick leave "
                    "compensation (uncapped by general sick-pay ceilings) plus insurer medical "
                    "coverage."
                ),
                ru=(
                    "Пострадавшим от производственной травмы выплачивается 100 процентов "
                    "среднего заработка по больничному без стандартного потолка МРП плюс страховое "
                    "возмещение."
                ),
                kz=(
                    "Өндірістік жарақат алған қызметкерлерге еңбекке жарамсыздық бойынша орташа "
                    "жалақысының 100 пайызы (стандартты АЕК шектеуінсіз) және сақтандыру өтемі "
                    "төленеді."
                ),
            ),
            obligations_limits=TrilingualText(
                en=(
                    "Organizations with more than 50 employees must establish a dedicated "
                    "occupational safety and health service reporting directly to the executive "
                    "head."
                ),
                ru=(
                    "В организациях с численностью более 50 работников создается отдельная служба "
                    "безопасности и охраны труда, подчиненная непосредственно первому руководителю."
                ),
                kz=(
                    "Қызметкерлерінің саны 50-ден асатын ұйымдарда тікелей бірінші басшыға "
                    "бағынатын жеке еңбек қауіпсіздігі және еңбекті қорғау қызметі құрылады."
                ),
            ),
            exceptions_special=TrilingualText(
                en=(
                    "Organizations with 50 or fewer employees may assign safety duties to a "
                    "qualified specialist part-time or contract an accredited external safety "
                    "organization."
                ),
                ru=(
                    "Организации до 50 работников вправе возложить функции охраны труда на "
                    "обученного специалиста по совместительству или привлечь стороннего эксперта."
                ),
                kz=(
                    "50-ге дейін қызметкері бар ұйымдар еңбекті қорғау міндеттерін оқытылған "
                    "маманға қоса жүктей алады немесе аккредиттелген ұйымды тарта алады."
                ),
            ),
            disputes_compliance=TrilingualText(
                en=(
                    "Concealing a workplace accident or operating without mandatory employee "
                    "accident insurance incurs heavy administrative penalties and full employer "
                    "liability."
                ),
                ru=(
                    "Сокрытие несчастного случая на производстве или отсутствие обязательного "
                    "страхования влечет крупные штрафы и полную материальную ответственность "
                    "работодателя."
                ),
                kz=(
                    "Өндірістік жазатайым оқиғаны жасыру немесе міндетті сақтандырудың болмауы "
                    "ірі айыппұлдарға және жұмыс берушінің толық материалдық жауапкершілігіне "
                    "әкеледі."
                ),
            ),
        ),
        TopicSpec(
            slug="lc70_part_time",
            doc_id="kz_labor_code_2015",
            source_type="labor_code",
            article_ref="LC-RK Art. 70",
            effective_date="2025-01-01",
            topic_name=TrilingualText(
                en="Part-Time Employment Rights & Proportionality",
                ru="Неполное рабочее время и права работников",
                kz="Толық емес жұмыс уақыты және қызметкер құқықтары",
            ),
            core_norm=TrilingualText(
                en=(
                    "Article 70 permits reduced daily hours or fewer working days per week by "
                    "mutual agreement without restricting annual leave duration or labor seniority."
                ),
                ru=(
                    "Статья 70 Трудового кодекса РК допускает неполный рабочий день или неполную "
                    "рабочую неделю по соглашению сторон без ограничения длительности отпуска и "
                    "стажа."
                ),
                kz=(
                    "Еңбек кодексінің 70-бабы тараптардың келісімімен жыл сайынғы демалыс "
                    "ұзақтығы мен еңбек өтілін шектемей, толық емес жұмыс күнін немесе аптасын "
                    "белгілеуге мүмкіндік береді."
                ),
            ),
            eligibility=TrilingualText(
                en=(
                    "Available to any employee by agreement, and mandatory upon written request "
                    "for pregnant women and parents of children under age 3."
                ),
                ru=(
                    "Доступно любому работнику по соглашению, а беременным женщинам и родителям "
                    "детей до 3 лет работодатель обязан установить неполный график по письменному "
                    "заявлению."
                ),
                kz=(
                    "Кез келген қызметкерге келісім бойынша беріледі, ал жүкті әйелдер мен "
                    "3 жасқа дейінгі баласы бар ата-аналардың жазбаша өтініші бойынша беруге "
                    "міндетті."
                ),
            ),
            documents_channel=TrilingualText(
                en=(
                    "Documented via the initial employment contract or a signed addendum "
                    "specifying "
                    "weekly hours, daily schedule, and proportional pay formula."
                ),
                ru=(
                    "Оформляется трудовым договором либо дополнительным соглашением с указанием "
                    "числа часов в неделю и порядка пропорциональной оплаты."
                ),
                kz=(
                    "Апталық сағат саны мен пропорционалды төлем тәртібі көрсетілген еңбек шарты "
                    "немесе қосымша келісім арқылы ресімделеді."
                ),
            ),
            deadlines_sla=TrilingualText(
                en=(
                    "Part-time arrangements may be set for a definite period or indefinitely and "
                    "reverted to full-time by mutual written addendum."
                ),
                ru=(
                    "Режим неполного рабочего времени устанавливается на определенный или "
                    "неопределенный срок и изменяется письменным соглашением сторон."
                ),
                kz=(
                    "Толық емес жұмыс уақыты белгілі бір немесе белгіленбеген мерзімге "
                    "қойылады және тараптардың жазбаша келісімімен өзгертіледі."
                ),
            ),
            guarantees_terms=TrilingualText(
                en=(
                    "Part-time employees retain the full minimum 24 calendar days of paid annual "
                    "leave, full seniority accrual, and proportional base salary."
                ),
                ru=(
                    "Работники на неполном времени сохраняют полные 24 календарных дня отпуска "
                    "и трудовой стаж; оплата производится пропорционально отработанному времени."
                ),
                kz=(
                    "Толық емес жұмыс уақытындағы қызметкерлердің 24 күнтізбелік күндік еңбек "
                    "демалысы мен еңбек өтілі толық сақталады; жалақы істелген уақытқа "
                    "пропорционал төленеді."
                ),
            ),
            obligations_limits=TrilingualText(
                en=(
                    "Employers may not unilaterally slash a full-time employee's hours without "
                    "following statutory change-of-working-conditions notice rules (15 calendar "
                    "days)."
                ),
                ru=(
                    "Работодатель не вправе в одностороннем порядке переводить на неполный день "
                    "без уведомления об изменении условий труда не менее чем за 15 календарных "
                    "дней."
                ),
                kz=(
                    "Жұмыс беруші еңбек жағдайларын өзгерту туралы кемінде 15 күнтізбелік күн "
                    "бұрын ескертпей, біржақты түрде толық емес күнге ауыстыруға құқылы емес."
                ),
            ),
            exceptions_special=TrilingualText(
                en=(
                    "Employees caring for a sick family member based on a medical certificate "
                    "also hold a statutory right to request part-time hours."
                ),
                ru=(
                    "Право требовать неполное рабочее время также имеют работники, ухаживающие "
                    "за больным членом семьи по медицинскому заключению."
                ),
                kz=(
                    "Медициналық қорытынды бойынша науқас отбасы мүшесіне күтім жасайтын "
                    "қызметкерлер де толық емес жұмыс уақытын талап етуге құқылы."
                ),
            ),
            disputes_compliance=TrilingualText(
                en=(
                    "Denying mandatory part-time requests from eligible caregivers or cutting "
                    "annual leave proportionally is unlawful and reviewable by labor inspectors."
                ),
                ru=(
                    "Отказ льготным категориям в неполном графике или пропорциональное урезание "
                    "дней отпуска незаконны и обжалуются в инспекции труда."
                ),
                kz=(
                    "Жеңілдігі бар санаттарға толық емес кесте беруден бас тарту немесе демалыс "
                    "күндерін қысқарту заңсыз және еңбек инспекциясында дауланады."
                ),
            ),
        ),
        TopicSpec(
            slug="lc133_sick_leave",
            doc_id="kz_labor_code_2015",
            source_type="labor_code",
            article_ref="LC-RK Art. 133",
            effective_date="2025-01-01",
            topic_name=TrilingualText(
                en="Temporary Disability (Sick Leave) Benefit & Cap",
                ru="Социальное пособие по временной нетрудоспособности",
                kz="Уақытша еңбекке жарамсыздық бойынша әлеуметтік жәрдемақы",
            ),
            core_norm=TrilingualText(
                en=(
                    "Article 133 obligates employers to pay temporary disability (sick leave) "
                    "benefits from company funds from the first day of illness until recovery."
                ),
                ru=(
                    "Статья 133 Трудового кодекса РК обязывает работодателя выплачивать пособие "
                    "по временной нетрудоспособности за счет собственных средств с первого дня "
                    "болезни."
                ),
                kz=(
                    "Еңбек кодексінің 133-бабы жұмыс берушіні науқастанған бірінші күннен бастап "
                    "өз қаражаты есебінен уақытша еңбекке жарамсыздық жәрдемақысын төлеуге "
                    "міндеттейді."
                ),
            ),
            eligibility=TrilingualText(
                en=(
                    "Paid to all employees presenting an official medical sick-leave certificate "
                    "(лист о временной нетрудоспособности) issued by a licensed Kazakhstan clinic."
                ),
                ru=(
                    "Выплачивается всем работникам при предоставлении официального листа о "
                    "временной нетрудоспособности от лицензированной медорганизации РК."
                ),
                kz=(
                    "ҚР лицензияланған медициналық ұйымы берген ресми уақытша еңбекке жарамсыздық "
                    "парағын ұсынған барлық қызметкерлерге төленеді."
                ),
            ),
            documents_channel=TrilingualText(
                en=(
                    "Submitted via paper medical certificate or electronic sick-leave sheet "
                    "synced through eGov/Damumed to HR payroll upon closure."
                ),
                ru=(
                    "Предоставляется в бумажном виде или в формате электронного больничного "
                    "листа в отдел кадров и бухгалтерию после закрытия."
                ),
                kz=(
                    "Жабылғаннан кейін кадр қызметі мен бухгалтерияға қағаз түрінде немесе "
                    "электрондық еңбекке жарамсыздық парағы форматында тапсырылады."
                ),
            ),
            deadlines_sla=TrilingualText(
                en=(
                    "Sick-leave benefit is calculated based on average daily earnings multiplied "
                    "by missed workdays and paid on the next regular payroll date."
                ),
                ru=(
                    "Пособие рассчитывается из среднего дневного заработка за рабочие дни "
                    "болезни и перечисляется в ближайший день выплаты заработной платы."
                ),
                kz=(
                    "Жәрдемақы ауырған жұмыс күндеріне орташа күндік жалақыдан есептеліп, "
                    "келесі кезекті жалақы төлеу күні аударылады."
                ),
            ),
            guarantees_terms=TrilingualText(
                en=(
                    "Standard monthly sick-leave payout is capped at 25 Monthly Calculation "
                    "Indices "
                    "(MCI / МРП) per calendar month unless a higher ceiling is agreed in company "
                    "policy."
                ),
                ru=(
                    "Стандартный предел выплаты пособия по одному больничному за месяц составляет "
                    "25 МРП, если работодатель не установил более высокий лимит."
                ),
                kz=(
                    "Бір айдағы стандартты жәрдемақы мөлшері 25 АЕК шегімен шектеледі, егер "
                    "жұмыс беруші жоғарырақ төлем шегін белгілемесе."
                ),
            ),
            obligations_limits=TrilingualText(
                en=(
                    "Sick leave is not paid for injuries sustained while committing a crime, "
                    "during unpaid leave, or due to intentional self-harm or alcohol intoxication."
                ),
                ru=(
                    "Пособие не выплачивается при травмах вследствие опьянения, умышленного "
                    "причинения вреда здоровью, совершения преступления или во время отпуска без "
                    "содержания."
                ),
                kz=(
                    "Жәрдемақы мас күйде алған жарақаттар, қасақана зиян келтіру, қылмыс жасау "
                    "немесе жалақы сақталмайтын демалыс кезінде төленбейді."
                ),
            ),
            exceptions_special=TrilingualText(
                en=(
                    "Work-related injuries, occupational diseases, and World War II veteran "
                    "equivalents receive 100 percent of average salary with no 25-MCI monthly cap."
                ),
                ru=(
                    "При производственной травме и профзаболевании пособие выплачивается в "
                    "размере 100 процентов среднего заработка без ограничения в 25 МРП."
                ),
                kz=(
                    "Өндірістік жарақат пен кәсіптік ауру кезінде жәрдемақы 25 АЕК шектеуінсіз "
                    "орташа жалақының 100 пайызы мөлшерінде төленеді."
                ),
            ),
            disputes_compliance=TrilingualText(
                en=(
                    "Continuous sick leave exceeding 2 months (except listed long-term illnesses) "
                    "may serve as a statutory termination ground only after medical-commission "
                    "review."
                ),
                ru=(
                    "Непрерывная нетрудоспособность свыше 2 месяцев (кроме утвержденного перечня "
                    "тяжелых заболеваний) может стать основанием расторжения только по "
                    "медзаключению."
                ),
                kz=(
                    "2 айдан астам үздіксіз еңбекке жарамсыздық (бекітілген ауыр аурулар тізімінен "
                    "басқа) тек медициналық қорытынды негізінде шарт бұзуға негіз бола алады."
                ),
            ),
        ),
        TopicSpec(
            slug="lc111_combining_jobs",
            doc_id="kz_labor_code_2015",
            source_type="labor_code",
            article_ref="LC-RK Art. 111",
            effective_date="2025-01-01",
            topic_name=TrilingualText(
                en="Combining Positions & Acting-Duties Allowance",
                ru="Совмещение должностей и доплата за исполнение обязанностей",
                kz="Лауазымдарды қоса атқару және қосымша ақы төлеу",
            ),
            core_norm=TrilingualText(
                en=(
                    "Article 111 requires mandatory additional pay when an employee performs extra "
                    "duties of another position, expands service scope, or covers an absent "
                    "colleague."
                ),
                ru=(
                    "Статья 111 Трудового кодекса РК гарантирует доплату работникам, выполняющим "
                    "наряду со своей работой обязанности по другой должности или замещающим "
                    "отсутствующего коллегу."
                ),
                kz=(
                    "Еңбек кодексінің 111-бабы негізгі жұмысымен қатар басқа лауазым міндеттерін "
                    "қоса атқарған немесе уақытша жоқ әріптесін алмастырған қызметкерлерге қосымша "
                    "ақы төлеуді міндеттейді."
                ),
            ),
            eligibility=TrilingualText(
                en=(
                    "Applies to internal job combination within regular working hours with the "
                    "employee's written consent; distinct from separate dual-employment "
                    "(совместительство)."
                ),
                ru=(
                    "Применяется при внутреннем совмещении в рамках основного рабочего времени с "
                    "письменного согласия работника; отличается от внешнего совместительства."
                ),
                kz=(
                    "Негізгі жұмыс уақыты шеңберінде қызметкердің жазбаша келісімімен ішкі қоса "
                    "атқаруға қолданылады; бөлек шартпен қоса атқарудан ерекшеленеді."
                ),
            ),
            documents_channel=TrilingualText(
                en=(
                    "Formalized by employer order citing employee written consent, scope of extra "
                    "duties, duration, and agreed percentage or fixed KZT allowance."
                ),
                ru=(
                    "Оформляется приказом работодателя с письменного согласия работника с "
                    "указанием объема обязанностей, срока и размера доплаты."
                ),
                kz=(
                    "Қосымша міндеттер көлемі, мерзімі және қосымша ақы мөлшері көрсетіліп, "
                    "қызметкердің жазбаша келісімімен жұмыс берушінің бұйрығымен ресімделеді."
                ),
            ),
            deadlines_sla=TrilingualText(
                en=(
                    "Either party may cancel the combined-duties arrangement early by providing "
                    "at least 3 working days written notice."
                ),
                ru=(
                    "Работник вправе отказаться, а работодатель — отменить поручение о совмещении "
                    "досрочно, письменно предупредив другую сторону не менее чем за 3 рабочих дня."
                ),
                kz=(
                    "Қызметкер қоса атқарудан бас тартуға, ал жұмыс беруші тапсырманы тоқтатуға "
                    "екінші тарапты кемінде 3 жұмыс күні бұрын жазбаша ескерту арқылы құқылы."
                ),
            ),
            guarantees_terms=TrilingualText(
                en=(
                    "Allowance size is negotiated by mutual agreement based on workload volume "
                    "and paid monthly with regular payroll."
                ),
                ru=(
                    "Размер доплаты устанавливается по соглашению сторон с учетом объема "
                    "дополнительной нагрузки и выплачивается ежемесячно с зарплатой."
                ),
                kz=(
                    "Қосымша ақы мөлшері қосымша жүктеме көлеміне қарай тараптардың келісімімен "
                    "белгіленіп, ай сайын жалақымен бірге төленеді."
                ),
            ),
            obligations_limits=TrilingualText(
                en=(
                    "For separate dual-employment (совместительство), combined daily work across "
                    "main and secondary jobs must not exceed 12 hours (8 main + 4 secondary)."
                ),
                ru=(
                    "При работе по совместительству (отдельный договор) суммарная ежедневная "
                    "продолжительность не может превышать 12 часов (8 часов основная + 4 часа "
                    "совместительство)."
                ),
                kz=(
                    "Бөлек шартпен қоса атқару кезінде негізгі және қосымша жұмыстың күнделікті "
                    "жиынтық ұзақтығы 12 сағаттан (8 негізгі + 4 қосымша) аспауы тиіс."
                ),
            ),
            exceptions_special=TrilingualText(
                en=(
                    "Extra-duty allowance is not mandatory if substituting an absent superior is "
                    "already explicitly included in a deputy's standard job description."
                ),
                ru=(
                    "Доплата за замещение временно отсутствующего не выплачивается, если такое "
                    "замещение прямо входит в должностные обязанности штатного заместителя."
                ),
                kz=(
                    "Уақытша жоқ басшыны алмастыру штаттық орынбасардың лауазымдық нұсқаулығында "
                    "тікелей көзделген болса, қосымша ақы төлеу міндеттелмейді."
                ),
            ),
            disputes_compliance=TrilingualText(
                en=(
                    "Assigning extra vacancy workload without written consent or agreed allowance "
                    "constitutes an unlawful unilateral change of work conditions."
                ),
                ru=(
                    "Возложение обязанностей вакантной должности без согласия и доплаты "
                    "признается незаконным изменением условий труда."
                ),
                kz=(
                    "Бос лауазым міндеттерін келісімсіз және қосымша ақысыз жүктеу еңбек "
                    "жағдайларын заңсыз өзгерту болып табылады."
                ),
            ),
        ),
        TopicSpec(
            slug="lc97_unpaid_leave",
            doc_id="kz_labor_code_2015",
            source_type="labor_code",
            article_ref="LC-RK Art. 97",
            effective_date="2025-01-01",
            topic_name=TrilingualText(
                en="Unpaid Leave & Mandatory 5-Day Family Event Leave",
                ru="Отпуск без сохранения заработной платы и 5 дней по семейным обстоятельствам",
                kz="Жалақы сақталмайтын демалыс және отбасылық 5 күндік демалыс",
            ),
            core_norm=TrilingualText(
                en=(
                    "Article 97 allows unpaid leave by mutual agreement and obligates employers "
                    "to grant up to 5 calendar days of unpaid leave for specified major family "
                    "events."
                ),
                ru=(
                    "Статья 97 Трудового кодекса РК допускает отпуск без содержания по соглашению "
                    "и обязывает работодателя предоставить до 5 календарных дней по важным "
                    "семейным событиям."
                ),
                kz=(
                    "Еңбек кодексінің 97-бабы келісім бойынша жалақы сақталмайтын демалыс беруге "
                    "рұқсат етеді және маңызды отбасылық оқиғаларға 5 күнтізбелік күнге дейін "
                    "демалыс беруді міндеттейді."
                ),
            ),
            eligibility=TrilingualText(
                en=(
                    "Mandatory 5-day unpaid leave covers marriage registration, birth of a child, "
                    "and death of close relatives (spouse, parents, children, siblings, "
                    "grandparents)."
                ),
                ru=(
                    "Обязательные до 5 календарных дней предоставляются при регистрации брака, "
                    "рождении ребенка и смерти близких родственников."
                ),
                kz=(
                    "Міндетті 5 күнтізбелік күнге дейінгі демалыс неке тіркеу, бала туу және "
                    "жақын туыстарының қайтыс болуы жағдайларында беріледі."
                ),
            ),
            documents_channel=TrilingualText(
                en=(
                    "Initiated strictly by the employee's written application attaching supporting "
                    "civil-registry notice where applicable, followed by an HR leave order."
                ),
                ru=(
                    "Оформляется исключительно по письменному заявлению работника с приложением "
                    "подтверждающих документов и изданием приказа работодателя."
                ),
                kz=(
                    "Тек қызметкердің жазбаша өтініші мен растайтын құжаттары негізінде жұмыс "
                    "берушінің бұйрығымен ресімделеді."
                ),
            ),
            deadlines_sla=TrilingualText(
                en=(
                    "Mandatory family-event leave takes effect immediately on the dates requested "
                    "by the employee without employer discretion to defer."
                ),
                ru=(
                    "Обязательный отпуск по семейным обстоятельствам предоставляется в указанные "
                    "работником даты без права работодателя переносить срок."
                ),
                kz=(
                    "Отбасылық жағдайларға байланысты міндетті демалыс жұмыс берушінің кейінге "
                    "шегеру құқығынсыз қызметкер көрсеткен күндері дереу беріледі."
                ),
            ),
            guarantees_terms=TrilingualText(
                en=(
                    "The employee's position and labor contract remain protected throughout "
                    "approved unpaid leave; employer may voluntarily grant paid family days via "
                    "policy."
                ),
                ru=(
                    "На период отпуска без сохранения зарплаты рабочее место сохраняется; "
                    "коллективным договором такие дни могут быть сделаны оплачиваемыми."
                ),
                kz=(
                    "Жалақы сақталмайтын демалыс кезеңінде жұмыс орны сақталады; ұжымдық шартта "
                    "бұл күндер ақылы етіп белгіленуі мүмкін."
                ),
            ),
            obligations_limits=TrilingualText(
                en=(
                    "Employers are strictly forbidden from forcing employees onto involuntary "
                    "unpaid leave during operational downtime (downtime must be paid under Art. "
                    "112)."
                ),
                ru=(
                    "Работодателю категорически запрещено принудительно отправлять персонал в "
                    "отпуск без содержания при простое (простой оплачивается по ст. 112)."
                ),
                kz=(
                    "Жұмыс берушіге бос тұрып қалу кезінде қызметкерлерді мәжбүрлі түрде ақысыз "
                    "демалысқа жіберуге қатаң тыйым салынады (бос тұру 112-баппен төленеді)."
                ),
            ),
            exceptions_special=TrilingualText(
                en=(
                    "Paid study leave (Art. 98) is governed separately for employees sitting "
                    "exams or defending theses at accredited universities."
                ),
                ru=(
                    "Учебный отпуск (ст. 98) регулируется отдельно для работников, сдающих "
                    "экзамены или защищающих диплом в аккредитованных вузах."
                ),
                kz=(
                    "Аккредиттелген ЖОО-да емтихан тапсыратын немесе диплом қорғайтын "
                    "қызметкерлер үшін оқу демалысы 98-баппен бөлек реттеледі."
                ),
            ),
            disputes_compliance=TrilingualText(
                en=(
                    "Coerced unpaid-leave applications can be challenged before the State Labor "
                    "Inspectorate to recover statutory downtime compensation (at least 50% average "
                    "wage)."
                ),
                ru=(
                    "Принудительное оформление отпуска без содержания обжалуется в инспекции "
                    "труда с требованием оплаты простоя не ниже 50 процентов среднего заработка."
                ),
                kz=(
                    "Ақысыз демалысқа мәжбүрлеп жіберу еңбек инспекциясында дауланып, бос тұру "
                    "уақытына орташа жалақының кемінде 50 пайызын өндіру талап етіледі."
                ),
            ),
        ),
        TopicSpec(
            slug="lc112_downtime",
            doc_id="kz_labor_code_2015",
            source_type="labor_code",
            article_ref="LC-RK Art. 112",
            effective_date="2025-01-01",
            topic_name=TrilingualText(
                en="Operational Downtime Payment Rules",
                ru="Оплата времени простоя по вине работодателя и сторон",
                kz="Бос тұрып қалу уақытына ақы төлеу тәртібі",
            ),
            core_norm=TrilingualText(
                en=(
                    "Article 112 mandates payment of at least 50 percent of average salary for "
                    "downtime caused by the employer, and at least statutory minimum wage for "
                    "external force-majeure downtime."
                ),
                ru=(
                    "Статья 112 Трудового кодекса РК устанавливает оплату простоя по вине "
                    "работодателя не ниже 50 процентов средней зарплаты, а по не зависящим "
                    "причинам — не ниже МЗП."
                ),
                kz=(
                    "Еңбек кодексінің 112-бабы жұмыс берушінің кінәсінен болған бос тұрып қалуға "
                    "орташа жалақының кемінде 50 пайызын, ал тараптарға тәуелсіз себептерде "
                    "кемінде ЕТЖ мөлшерінде төлеуді белгілейді."
                ),
            ),
            eligibility=TrilingualText(
                en=(
                    "Applies whenever work temporarily halts due to economic, technological, "
                    "organizational, or natural events beyond the employee's fault."
                ),
                ru=(
                    "Применяется при временной приостановке работы по экономическим, "
                    "технологическим, организационным или природным причинам без вины работника."
                ),
                kz=(
                    "Қызметкердің кінәсінсіз экономикалық, технологиялық, ұйымдастырушылық "
                    "немесе табиғи себептермен жұмыс уақытша тоқтағанда қолданылады."
                ),
            ),
            documents_channel=TrilingualText(
                en=(
                    "Employer issues a formal downtime order stating cause, start/end dates, "
                    "affected departments, and whether staff must remain on site."
                ),
                ru=(
                    "Оформляется приказом работодателя с указанием причин, дат начала и "
                    "окончания простоя, перечня подразделений и порядка присутствия работников."
                ),
                kz=(
                    "Бос тұру себептері, басталу және аяқталу күндері, бөлімшелер тізімі "
                    "көрсетілген жұмыс берушінің бұйрығымен ресімделеді."
                ),
            ),
            deadlines_sla=TrilingualText(
                en=(
                    "Downtime payments are disbursed on the regular monthly payroll schedule; "
                    "temporary transfer to another role during downtime cannot exceed the downtime "
                    "period."
                ),
                ru=(
                    "Оплата простоя перечисляется в обычные сроки выплаты зарплаты; временный "
                    "перевод на другую работу допускается на весь период простоя."
                ),
                kz=(
                    "Бос тұру төлемі әдеттегі жалақы төлеу мерзімдерінде аударылады; басқа "
                    "жұмысқа уақытша ауыстыру бос тұру кезеңінен аспауы тиіс."
                ),
            ),
            guarantees_terms=TrilingualText(
                en=(
                    "If temporarily transferred to a lower-paid role during downtime (Art. 42), "
                    "employees receive pay for performed work at least equal to statutory downtime "
                    "floors."
                ),
                ru=(
                    "При временном переводе на другую работу в период простоя (ст. 42) оплата "
                    "производится по выполняемой работе с учетом гарантий Трудового кодекса."
                ),
                kz=(
                    "Бос тұру кезеңінде басқа жұмысқа уақытша ауыстырылғанда (42-бап) ақы "
                    "орындалатын жұмыс бойынша Еңбек кодексінің кепілдіктері сақтала отырып "
                    "төленеді."
                ),
            ),
            obligations_limits=TrilingualText(
                en=(
                    "Downtime caused directly by the employee's own proven fault is not paid; "
                    "employees must promptly report equipment breakdown causing a work halt."
                ),
                ru=(
                    "Время простоя, допущенного по доказанной вине самого работника, оплате не "
                    "подлежит; работник обязан немедленно сообщить о поломке оборудования."
                ),
                kz=(
                    "Қызметкердің өз кінәсінен туындаған бос тұру уақыты төленбейді; қызметкер "
                    "жабдықтың істен шыққаны туралы дереу хабарлауға міндетті."
                ),
            ),
            exceptions_special=TrilingualText(
                en=(
                    "Collective or employment contracts may set employer-fault downtime pay "
                    "above 50 percent (e.g., 75-100 percent of base salary)."
                ),
                ru=(
                    "Коллективным или трудовым договором может быть установлен более высокий "
                    "размер оплаты простоя (например, 75–100 процентов от оклада)."
                ),
                kz=(
                    "Ұжымдық немесе еңбек шартында бос тұру уақытына 50 пайыздан жоғары "
                    "(мысалы, 75–100 пайыз) төлем мөлшері белгіленуі мүмкін."
                ),
            ),
            disputes_compliance=TrilingualText(
                en=(
                    "Disputes over whether a stoppage resulted from employer fault versus force "
                    "majeure are resolved through the conciliation commission and civil courts."
                ),
                ru=(
                    "Споры о квалификации причин простоя (вина работодателя или форс-мажор) "
                    "разрешаются согласительной комиссией и судом."
                ),
                kz=(
                    "Бос тұру себептерін (жұмыс берушінің кінәсі немесе форс-мажор) саралау "
                    "даулары келісім комиссиясы мен сот арқылы шешіледі."
                ),
            ),
        ),
        TopicSpec(
            slug="lc156_collective_agreement",
            doc_id="kz_labor_code_2015",
            source_type="labor_code",
            article_ref="LC-RK Art. 156",
            effective_date="2025-01-01",
            topic_name=TrilingualText(
                en="Collective Agreement Negotiation & Monitoring",
                ru="Коллективный договор, переговоры и регистрация",
                kz="Ұжымдық шарт, келіссөздер және мониторинг",
            ),
            core_norm=TrilingualText(
                en=(
                    "Article 156 enables employers and employee representatives (trade unions or "
                    "elected delegates) to conclude a collective agreement enhancing statutory "
                    "labor standards."
                ),
                ru=(
                    "Статья 156 Трудового кодекса РК регулирует заключение коллективного договора "
                    "между работодателем и представителями работников для расширения трудовых "
                    "гарантий."
                ),
                kz=(
                    "Еңбек кодексінің 156-бабы еңбек кепілдіктерін кеңейту мақсатында жұмыс "
                    "беруші мен қызметкерлер өкілдері арасында ұжымдық шарт жасауды реттейді."
                ),
            ),
            eligibility=TrilingualText(
                en=(
                    "Any party (employer or workers) may initiate collective bargaining; the "
                    "resulting agreement covers all employees who submit written accession if not "
                    "union members."
                ),
                ru=(
                    "Инициировать переговоры вправе любая сторона; действие договора "
                    "распространяется "
                    "на членов профсоюза и работников, подавших письменное заявление о "
                    "присоединении."
                ),
                kz=(
                    "Келіссөздерді кез келген тарап бастай алады; шарт кәсіподақ мүшелеріне және "
                    "қосылу туралы жазбаша өтініш берген қызметкерлерге қолданылады."
                ),
            ),
            documents_channel=TrilingualText(
                en=(
                    "Negotiated by a parity bilateral commission and submitted by the employer to "
                    "the local labor inspection authority for statutory monitoring."
                ),
                ru=(
                    "Проект разрабатывается двусторонней комиссией, подписывается сторонами и "
                    "направляется работодателем в местную инспекцию труда для мониторинга."
                ),
                kz=(
                    "Жоба екіжақты комиссиямен әзірленіп, қол қойылған соң жұмыс беруші оны "
                    "жергілікті еңбек инспекциясына мониторингке жолдайды."
                ),
            ),
            deadlines_sla=TrilingualText(
                en=(
                    "The other party must begin negotiations within 10 working days of receiving "
                    "a bargaining proposal; signed agreements must be filed with labor inspection "
                    "within 1 month."
                ),
                ru=(
                    "Вторая сторона обязана приступить к переговорам в течение 10 рабочих дней; "
                    "подписанный договор направляется в инспекцию труда в течение 1 месяца."
                ),
                kz=(
                    "Екінші тарап ұсынысты алғаннан кейін 10 жұмыс күні ішінде келіссөз бастауға, "
                    "ал қол қойылған шарт 1 ай ішінде еңбек инспекциясына ұсынылуға тиіс."
                ),
            ),
            guarantees_terms=TrilingualText(
                en=(
                    "Collective agreements commonly cover wage indexation formulas, extra leave "
                    "days, meal/transport subsidies, training budgets, and conciliation procedures."
                ),
                ru=(
                    "Коллективный договор обычно закрепляет порядок индексации зарплаты, "
                    "дополнительные отпуска, социальные льготы, обучение и работу согласительной "
                    "комиссии."
                ),
                kz=(
                    "Ұжымдық шарт әдетте жалақыны индекстеуді, қосымша демалыстарды, әлеуметтік "
                    "жеңілдіктерді, оқытуды және келісім комиссиясының жұмысын бекітеді."
                ),
            ),
            obligations_limits=TrilingualText(
                en=(
                    "Clauses of a collective agreement that worsen employee conditions compared "
                    "to the Labor Code are automatically void and unenforceable."
                ),
                ru=(
                    "Положения коллективного договора, ухудшающие положение работников по "
                    "сравнению с Трудовым кодексом РК, признаются недействительными."
                ),
                kz=(
                    "ҚР Еңбек кодексімен салыстырғанда қызметкерлердің жағдайын нашарлататын "
                    "ұжымдық шарт тармақтары жарамсыз деп танылады."
                ),
            ),
            exceptions_special=TrilingualText(
                en=(
                    "During company reorganization or change of shareholder ownership, an active "
                    "collective agreement remains valid for 3 months while parties negotiate "
                    "renewal."
                ),
                ru=(
                    "При реорганизации или смене собственника компании действующий коллективный "
                    "договор сохраняет силу в течение 3 месяцев на период переговоров."
                ),
                kz=(
                    "Ұйым қайта ұйымдастырылғанда немесе меншік иесі ауысқанда қолданыстағы "
                    "ұжымдық шарт келіссөздер жүргізу үшін 3 ай бойы күшін сақтайды."
                ),
            ),
            disputes_compliance=TrilingualText(
                en=(
                    "Unjustified refusal to negotiate or failure to honor signed collective "
                    "commitments triggers administrative penalties under Kazakhstan labor law."
                ),
                ru=(
                    "Уклонение от переговоров или невыполнение обязательств коллективного договора "
                    "влечет административную ответственность по КоАП РК."
                ),
                kz=(
                    "Келіссөздерден жалтару немесе ұжымдық шарт міндеттемелерін орындамау ҚР "
                    "ӘҚБтК бойынша әкімшілік жауапкершілікке әкеп соғады."
                ),
            ),
        ),
    ]


def _egov_service_topics() -> list[TopicSpec]:
    return [
        TopicSpec(
            slug="egov01_eds_renewal",
            doc_id="kz_egov_services_2025",
            source_type="egov_service",
            article_ref="eGov-SVC-001",
            effective_date="2025-02-01",
            topic_name=TrilingualText(
                en="Electronic Digital Signature (EDS / ЭЦП) Issuance & Renewal",
                ru="Получение и продление ЭЦП онлайн через eGov / НУЦ РК",
                kz="ЭЦҚ (электрондық цифрлық қолтаңба) алу және ұзарту",
            ),
            core_norm=TrilingualText(
                en=(
                    "Citizens and legal entities can obtain or renew Kazakhstan NCA (НУЦ РК) "
                    "Electronic Digital Signature (EDS) keys completely online using biometric "
                    "video verification without visiting a PSC (ЦОН)."
                ),
                ru=(
                    "Физические и юридические лица могут получить или перевыпустить ключи ЭЦП "
                    "НУЦ РК полностью онлайн через биометрическую идентификацию без визита в ЦОН."
                ),
                kz=(
                    "Жеке және заңды тұлғалар ХҚКО-ға бармай-ақ биометриялық бейне сәйкестендіру "
                    "арқылы ҚР ҰКО ЭЦҚ кілттерін толығымен онлайн ала немесе ұзарта алады."
                ),
            ),
            eligibility=TrilingualText(
                en=(
                    "Available to individuals with an active phone number registered in the "
                    "Mobile Citizens Database (БМГ) and legal-entity first executives."
                ),
                ru=(
                    "Доступно гражданам и резидентам с номером телефона, зарегистрированным в "
                    "Базе мобильных граждан (БМГ), а также первым руководителям юридических лиц."
                ),
                kz=(
                    "Мобильді азаматтар базасында (МАБ) тіркелген телефон нөмірі бар жеке "
                    "тұлғаларға және заңды тұлғалардың бірінші басшыларына қолжетімді."
                ),
            ),
            documents_channel=TrilingualText(
                en=(
                    "Completed on pki.gov.kz, egov.kz, or the eGov Mobile app with NCALayer "
                    "installed on desktop; requires valid national ID card and webcam/smartphone "
                    "camera."
                ),
                ru=(
                    "Оформляется на портале pki.gov.kz, egov.kz или в приложении eGov Mobile с "
                    "установленным NCALayer; требуется удостоверение личности и камера."
                ),
                kz=(
                    "pki.gov.kz, egov.kz порталында немесе eGov Mobile қосымшасында NCALayer "
                    "арқылы ресімделеді; жеке куәлік пен смартфон не компьютер камерасы қажет."
                ),
            ),
            deadlines_sla=TrilingualText(
                en=(
                    "Online biometric EDS issuance takes 5 to 15 minutes; filesystem GOST/RSA "
                    "keys remain valid for 1 year and hardware-token keys (Kaztoken/eToken) for 3 "
                    "years."
                ),
                ru=(
                    "Онлайн-выпуск ЭЦП по биометрии занимает 5–15 минут; ключи на файловом "
                    "носителе действуют 1 год, на защищенном токене (Kaztoken/eToken) — 3 года."
                ),
                kz=(
                    "Биометрия арқылы ЭЦҚ шығару 5–15 минут алады; файлдық жүйедегі кілттер "
                    "1 жыл, ал қорғалған токендегі (Kaztoken/eToken) кілттер 3 жыл жарамды."
                ),
            ),
            guarantees_terms=TrilingualText(
                en=(
                    "Issuance, renewal, and revocation of NCA RK Electronic Digital Signature "
                    "certificates are provided free of charge (0 KZT state fee)."
                ),
                ru=(
                    "Выпуск, продление и отзыв сертификатов ЭЦП НУЦ РК предоставляются полностью "
                    "бесплатно (госпошлина 0 тенге)."
                ),
                kz=(
                    "ҚР ҰКО ЭЦҚ сертификаттарын шығару, ұзарту және кері қайтару толығымен "
                    "тегін көрсетіледі (мемлекеттік баж 0 теңге)."
                ),
            ),
            obligations_limits=TrilingualText(
                en=(
                    "Sharing personal EDS key files or passwords with third parties is prohibited "
                    "by Kazakhstan law on electronic documents and incurs administrative liability."
                ),
                ru=(
                    "Передача личных файлов ЭЦП и пароля третьим лицам запрещена законом РК об "
                    "электронном документе и влечет административный штраф."
                ),
                kz=(
                    "Жеке ЭЦҚ кілттері мен құпиясөзін үшінші тұлғаларға беру ҚР электрондық "
                    "құжат туралы заңымен тыйым салынған және әкімшілік айыппұлға әкеледі."
                ),
            ),
            exceptions_special=TrilingualText(
                en=(
                    "If biometric face match fails or the citizen lacks a BMG-linked phone, "
                    "the applicant completes identity confirmation in person at any PSC (ЦОН)."
                ),
                ru=(
                    "Если биометрическая проверка не пройдена или номер не привязан к БМГ, "
                    "подтверждение личности выполняется очно в ближайшем отделении ЦОН."
                ),
                kz=(
                    "Биометриялық тексеру сәтсіз аяқталса немесе нөмір МАБ-та тіркелмесе, жеке "
                    "басты растау кез келген ХҚКО бөлімшесінде офлайн жүргізіледі."
                ),
            ),
            disputes_compliance=TrilingualText(
                en=(
                    "Compromised or lost EDS keys must be immediately revoked in the pki.gov.kz "
                    "personal cabinet or via 1414 support center to block unauthorized signing."
                ),
                ru=(
                    "При утере или компрометации ключей ЭЦП следует немедленно отозвать их в "
                    "личном кабинете pki.gov.kz или через контакт-центр 1414."
                ),
                kz=(
                    "ЭЦҚ кілттері жоғалған немесе компрометацияланған жағдайда рұқсатсыз қол "
                    "қоюды бұғаттау үшін pki.gov.kz кабинетінде немесе 1414 арқылы дереу кері "
                    "қайтару қажет."
                ),
            ),
        ),
        TopicSpec(
            slug="egov02_address_registration",
            doc_id="kz_egov_services_2025",
            source_type="egov_service",
            article_ref="eGov-SVC-002",
            effective_date="2025-02-01",
            topic_name=TrilingualText(
                en="Permanent & Temporary Residence Address Registration",
                ru="Регистрация по месту жительства (прописка) через eGov",
                kz="Тұрғылықты жері бойынша тіркеу (eGov.kz)",
            ),
            core_norm=TrilingualText(
                en=(
                    "Citizens register permanent or temporary residence online via eGov.kz with "
                    "instant digital confirmation by the property owner via EDS or SMS code."
                ),
                ru=(
                    "Граждане оформляют постоянную или временную регистрацию по месту жительства "
                    "онлайн на eGov.kz с подтверждением собственника жилья по ЭЦП или SMS-коду."
                ),
                kz=(
                    "Азаматтар тұрақты немесе уақытша тұрғылықты жері бойынша тіркеуді eGov.kz "
                    "арқылы тұрғын үй иесінің ЭЦҚ немесе SMS растауымен онлайн ресімдейді."
                ),
            ),
            eligibility=TrilingualText(
                en=(
                    "Available to Kazakhstan citizens and residence-permit holders registering "
                    "at residential properties recorded in the State Real Estate Register."
                ),
                ru=(
                    "Доступно гражданам РК и обладателям вида на жительство для регистрации в "
                    "жилых помещениях, зарегистрированных в Государственной базе недвижимости."
                ),
                kz=(
                    "Жылжымайтын мүлік мемлекеттік тізілімінде тіркелген тұрғын үйлерге ҚР "
                    "азаматтары мен тұруға ықтиярхаты бар тұлғалар тіркеле алады."
                ),
            ),
            documents_channel=TrilingualText(
                en=(
                    "Submitted on eGov.kz ('Residence Registration' service) or eGov Mobile using "
                    "the applicant's EDS and the homeowner's cadastral/RCA property address."
                ),
                ru=(
                    "Подается на портале eGov.kz в разделе 'Регистрация по месту жительства' "
                    "или в eGov Mobile с указанием РКА адреса и подтверждением собственника."
                ),
                kz=(
                    "eGov.kz порталындағы 'Тұрғылықты жері бойынша тіркеу' бөлімінде немесе "
                    "eGov Mobile арқылы мекенжайдың ТМТ кодын көрсетіп беріледі."
                ),
            ),
            deadlines_sla=TrilingualText(
                en=(
                    "Online registration updates the State Individuals Database within 10-15 "
                    "minutes after owner approval; relocation must be registered within 10 "
                    "calendar days."
                ),
                ru=(
                    "Обновление адреса в ГБД ФЛ происходит за 10–15 минут после согласия "
                    "собственника; при переезде необходимо зарегистрироваться в течение 10 "
                    "календарных дней."
                ),
                kz=(
                    "Үй иесі растағаннан кейін 10–15 минут ішінде деректер базасында мекенжай "
                    "жаңарады; көшкен кезде 10 күнтізбелік күн ішінде тіркелу қажет."
                ),
            ),
            guarantees_terms=TrilingualText(
                en=(
                    "Address registration and homeowner de-registration of former occupants on "
                    "eGov.kz are free of charge (0 KZT)."
                ),
                ru=(
                    "Регистрация по месту жительства и снятие с регистрации прежних жильцов "
                    "собственником на eGov.kz осуществляются бесплатно (0 тенге)."
                ),
                kz=(
                    "eGov.kz порталында тұрғылықты жері бойынша тіркеу және үй иесінің бұрынғы "
                    "тұрғындарды тіркеуден шығаруы тегін (0 теңге) жүргізіледі."
                ),
            ),
            obligations_limits=TrilingualText(
                en=(
                    "Living without registration for over 10 days to 1 month incurs a warning, "
                    "and over 1 month triggers an administrative fine; fictitious mass "
                    "registration is penalized."
                ),
                ru=(
                    "Проживание без регистрации от 10 дней до 1 месяца влечет предупреждение, "
                    "свыше 1 месяца — административный штраф; фиктивная прописка также наказуема."
                ),
                kz=(
                    "10 күннен 1 айға дейін тіркеусіз тұру ескертуге, 1 айдан асса әкімшілік "
                    "айыппұлға әкеледі; жалған тіркеуге де жауапкершілік көзделген."
                ),
            ),
            exceptions_special=TrilingualText(
                en=(
                    "Children under age 14 are registered automatically at either parent's address "
                    "without separate homeowner consent if the parent is already registered there."
                ),
                ru=(
                    "Дети до 14 лет регистрируются по адресу одного из родителей в упрощенном "
                    "порядке онлайн при наличии регистрации родителя."
                ),
                kz=(
                    "14 жасқа дейінгі балалар ата-анасының бірінің тіркелген мекенжайы бойынша "
                    "жеңілдетілген онлайн тәртіппен тіркеледі."
                ),
            ),
            disputes_compliance=TrilingualText(
                en=(
                    "Property owners can inspect the full list of persons registered at their "
                    "address on eGov.kz and remove unauthorized occupants online in minutes."
                ),
                ru=(
                    "Собственник жилья вправе проверить полный список прописанных лиц на eGov.kz "
                    "и выписать посторонних жильцов онлайн без их согласия."
                ),
                kz=(
                    "Тұрғын үй иесі eGov.kz арқылы өз мекенжайында тіркелгендердің толық тізімін "
                    "тексеріп, бөгде тұлғаларды олардың келісімінсіз онлайн тіркеуден шығара алады."
                ),
            ),
        ),
        TopicSpec(
            slug="egov03_id_passport",
            doc_id="kz_egov_services_2025",
            source_type="egov_service",
            article_ref="eGov-SVC-003",
            effective_date="2025-02-01",
            topic_name=TrilingualText(
                en="National ID Card & Passport Issuance and Replacement",
                ru="Выдача и замена удостоверения личности и паспорта РК",
                kz="Жеке куәлік пен ҚР паспортын беру және ауыстыру",
            ),
            core_norm=TrilingualText(
                en=(
                    "Citizens obtain or replace Kazakhstan national ID cards (valid 10 years from "
                    "age 16) and biometric passports (36 or 48 pages) via PSC (ЦОН) or eGov online "
                    "renewal."
                ),
                ru=(
                    "Граждане РК оформляют и заменяют удостоверение личности (срок 10 лет с 16 "
                    "лет) и биометрический паспорт (36 или 48 страниц) через ЦОН либо "
                    "онлайн-сервис eGov."
                ),
                kz=(
                    "ҚР азаматтары жеке куәлікті (16 жастан бастап 10 жылға) және биометриялық "
                    "паспортты (36 немесе 48 беттік) ХҚКО немесе eGov онлайн сервисі арқылы "
                    "ресімдейді."
                ),
            ),
            eligibility=TrilingualText(
                en=(
                    "Mandatory for Kazakhstan citizens upon turning 16, expiry, name change, "
                    "damage, or loss; online replacement pilot applies to expiring ID cards."
                ),
                ru=(
                    "Обязательно при достижении 16 лет, истечении срока, смене ФИО, порче или "
                    "утере; онлайн-замена доступна для удостоверений с истекающим сроком действия."
                ),
                kz=(
                    "16 жасқа толғанда, мерзімі өткенде, тегі ауысқанда, бүлінгенде не жоғалғанда "
                    "міндетті; мерзімі бітіп келе жатқан жеке куәлікті онлайн ауыстыруға болады."
                ),
            ),
            documents_channel=TrilingualText(
                en=(
                    "Requires existing ID/passport (or birth certificate for first issuance), "
                    "state-duty receipt, and live digital photo captured at PSC or eGov Mobile."
                ),
                ru=(
                    "Требуются прежний документ (или свидетельство о рождении), квитанция об "
                    "оплате госпошлины и цифровое фото в ЦОН или через eGov Mobile."
                ),
                kz=(
                    "Бұрынғы құжат (немесе туу туралы куәлік), мемлекеттік баж төлемі түбіртегі "
                    "және ХҚКО не eGov Mobile арқылы цифрлық фотосурет қажет."
                ),
            ),
            deadlines_sla=TrilingualText(
                en=(
                    "Standard issuance takes 15 working days; expedited Category 1 processing "
                    "takes 1 working day in Astana, Almaty, Shymkent, and Aktobe (3 working days "
                    "Category 2)."
                ),
                ru=(
                    "Стандартный срок изготовления — 15 рабочих дней; ускоренное оформление 1-й "
                    "категории занимает 1 рабочий день в Астане, Алматы, Шымкенте и Актобе (2-я "
                    "категория — 3 дня)."
                ),
                kz=(
                    "Стандартты дайындау мерзімі — 15 жұмыс күні; Астана, Алматы, Шымкент және "
                    "Ақтөбе қалаларында 1-санатты жеделдету — 1 жұмыс күні (2-санат — 3 жұмыс "
                    "күні)."
                ),
            ),
            guarantees_terms=TrilingualText(
                en=(
                    "State duty equals 0.2 MCI for a national ID card, 8 MCI for a 36-page adult "
                    "passport, 12 MCI for a 48-page passport, and 4 MCI for a child passport (24 "
                    "pages)."
                ),
                ru=(
                    "Госпошлина составляет 0.2 МРП за удостоверение личности, 8 МРП за паспорт "
                    "36 страниц, 12 МРП за 48 страниц и 4 МРП за детский паспорт (24 страницы)."
                ),
                kz=(
                    "Мемлекеттік баж жеке куәлікке 0.2 АЕК, 36 беттік паспортқа 8 АЕК, 48 беттік "
                    "паспортқа 12 АЕК және балалар паспортына (24 бет) 4 АЕК құрайды."
                ),
            ),
            obligations_limits=TrilingualText(
                en=(
                    "Applying for ID replacement within 30 calendar days before expiry avoids "
                    "fines; "
                    "using an expired ID over 1 month triggers an administrative penalty."
                ),
                ru=(
                    "Подача на замену за 30 дней до истечения срока освобождает от штрафа; "
                    "проживание по просроченному удостоверению свыше 1 месяца влечет штраф."
                ),
                kz=(
                    "Мерзімі бітуіне 30 күн қалғанда ауыстыруға өтініш беру айыппұлдан босатады; "
                    "мерзімі өткен куәлікпен 1 айдан астам жүру әкімшілік айыппұлға әкеледі."
                ),
            ),
            exceptions_special=TrilingualText(
                en=(
                    "Persons with disabilities, veterans, orphans, and mothers awarded Altyn Alqa "
                    "or Kumis Alqa are exempt from national ID and passport state duties."
                ),
                ru=(
                    "От уплаты госпошлины освобождены лица с инвалидностью, ветераны, дети-сироты "
                    "и многодетные матери с подвесками Алтын алқа и Күміс алқа."
                ),
                kz=(
                    "Мүгедектігі бар тұлғалар, ардагерлер, жетім балалар және Алтын алқа мен "
                    "Күміс алқа иегерлері мемлекеттік баж төлеуден босатылады."
                ),
            ),
            disputes_compliance=TrilingualText(
                en=(
                    "Digital ID cards displayed in eGov Mobile carry full domestic legal validity "
                    "equivalent to plastic cards for banking, domestic flights, and public "
                    "agencies."
                ),
                ru=(
                    "Цифровое удостоверение личности в eGov Mobile юридически приравнено к "
                    "оригиналу на территории РК для банков, внутренних рейсов и госорганов."
                ),
                kz=(
                    "eGov Mobile қосымшасындағы цифрлық жеке куәлік ҚР аумағында банктер, ішкі "
                    "әуе рейстері және мемлекеттік органдар үшін қағаз/пластик түпнұсқаға "
                    "теңестірілген."
                ),
            ),
        ),
        TopicSpec(
            slug="egov04_sole_proprietor",
            doc_id="kz_egov_services_2025",
            source_type="egov_service",
            article_ref="eGov-SVC-004",
            effective_date="2025-02-01",
            topic_name=TrilingualText(
                en="Sole Proprietor (IP / ЖК) Notification Registration",
                ru="Уведомительная регистрация индивидуального предпринимателя (ИП)",
                kz="Жеке кәсіпкерді (ЖК) хабарлама тәртібімен тіркеу",
            ),
            core_norm=TrilingualText(
                en=(
                    "Kazakhstan operates a notification-based registration procedure for Sole "
                    "Proprietors (ИП / ЖК) completed online via elicense.kz, eGov, or partner "
                    "banking apps."
                ),
                ru=(
                    "В Казахстане действует уведомительный порядок регистрации ИП, оформляемый "
                    "онлайн через elicense.kz, eGov.kz или приложения банков-партнеров."
                ),
                kz=(
                    "Қазақстанда жеке кәсіпкерді (ЖК) тіркеу elicense.kz, eGov.kz немесе серіктес "
                    "банк қосымшалары арқылы онлайн хабарлама тәртібімен жүргізіледі."
                ),
            ),
            eligibility=TrilingualText(
                en=(
                    "Open to adult citizens of Kazakhstan, kandas (қандас), and permanent "
                    "residents of EAEU member states without active court entrepreneurship bans."
                ),
                ru=(
                    "Доступно совершеннолетним гражданам РК, кандасам и постоянно проживающим "
                    "гражданам стран ЕАЭС при отсутствии судебного запрета на предпринимательство."
                ),
                kz=(
                    "Кәсіпкерлікке сот тыйымы жоқ кәмелетке толған ҚР азаматтарына, қандастарға "
                    "және ЕАЭО елдерінің тұрақты тұратын азаматтарына қолжетімді."
                ),
            ),
            documents_channel=TrilingualText(
                en=(
                    "Applicant submits an electronic commencement notification signed with EDS "
                    "specifying business name, legal address, and OKED activity classification "
                    "codes."
                ),
                ru=(
                    "Подается электронное уведомление о начале деятельности с подписью ЭЦП, "
                    "указанием наименования ИП, адреса и кодов видов деятельности ОКЭД."
                ),
                kz=(
                    "ЭЦҚ-мен қол қойылған қызметті бастау туралы электрондық хабарламада ЖК "
                    "атауы, мекенжайы және ЭҚЖЖ (ОКЭД) қызмет кодтары көрсетіледі."
                ),
            ),
            deadlines_sla=TrilingualText(
                en=(
                    "Electronic notification confirmation (талон о приеме уведомления) is "
                    "issued within 1 working day, and typically within 15-30 minutes online."
                ),
                ru=(
                    "Талон о приеме уведомления о регистрации ИП формируется в течение 1 "
                    "рабочего дня (на практике за 15–30 минут онлайн)."
                ),
                kz=(
                    "ЖК тіркеу туралы хабарламаны қабылдау талоны 1 жұмыс күні ішінде (іс жүзінде "
                    "онлайн 15–30 минутта) қалыптасады."
                ),
            ),
            guarantees_terms=TrilingualText(
                en=(
                    "Notification registration, OKED code updates, and temporary suspension of "
                    "sole-proprietor status on elicense.kz carry zero state registration fee."
                ),
                ru=(
                    "Регистрация ИП, изменение кодов ОКЭД и приостановление деятельности через "
                    "elicense.kz осуществляются без уплаты государственной пошлины."
                ),
                kz=(
                    "elicense.kz порталы арқылы ЖК тіркеу, ЭҚЖЖ кодтарын өзгерту және қызметті "
                    "уақытша тоқтата тұру мемлекеттік бажсыз (тегін) жүргізіледі."
                ),
            ),
            obligations_limits=TrilingualText(
                en=(
                    "Civil servants and active military personnel are barred from registering as "
                    "sole proprietors; licensed activities require separate sector permits before "
                    "operating."
                ),
                ru=(
                    "Государственным служащим и военнослужащим запрещено открывать ИП; для "
                    "лицензируемых видов деятельности требуется отдельное разрешение."
                ),
                kz=(
                    "Мемлекеттік қызметшілер мен әскери қызметшілерге ЖК ашуға тыйым салынады; "
                    "лицензияланатын қызметтер үшін бөлек рұқсат алу қажет."
                ),
            ),
            exceptions_special=TrilingualText(
                en=(
                    "Joint sole proprietorship (совместное ИП) allows spouses or family farms to "
                    "operate under shared ownership by filing a joint power of attorney."
                ),
                ru=(
                    "Совместное предпринимательство (семейное ИП, крестьянское хозяйство) "
                    "оформляется при наличии доверенности от всех участников."
                ),
                kz=(
                    "Бірлескен жеке кәсіпкерлік (отбасылық ЖК, шаруа қожалығы) барлық "
                    "қатысушылардың сенімхаты негізінде ресімделеді."
                ),
            ),
            disputes_compliance=TrilingualText(
                en=(
                    "Changes to business address, name, or OKED codes must be submitted online "
                    "within 10 working days via elicense.kz to keep registry records accurate."
                ),
                ru=(
                    "Изменение адреса, названия или кодов ОКЭД подлежит уведомлению на "
                    "elicense.kz в течение 10 рабочих дней для актуализации реестра."
                ),
                kz=(
                    "Мекенжай, атау немесе ЭҚЖЖ кодтары өзгерген жағдайда 10 жұмыс күні ішінде "
                    "elicense.kz арқылы хабарлама жіберу қажет."
                ),
            ),
        ),
        TopicSpec(
            slug="egov05_birth_registration",
            doc_id="kz_egov_services_2025",
            source_type="egov_service",
            article_ref="eGov-SVC-005",
            effective_date="2025-02-01",
            topic_name=TrilingualText(
                en="Proactive Birth Registration & Child IIN Assignment",
                ru="Проактивная регистрация рождения ребенка и присвоение ИИН",
                kz="Баланың тууын проактивті тіркеу және ЖСН беру",
            ),
            core_norm=TrilingualText(
                en=(
                    "Kazakhstan provides a proactive SMS composite service through 1414 allowing "
                    "parents to register a newborn's name, birth certificate, child IIN, and "
                    "benefits right from the maternity hospital."
                ),
                ru=(
                    "В Казахстане действует проактивная SMS-услуга через 1414, позволяющая "
                    "оформить свидетельство о рождении, ИИН ребенка, прописку и пособия сразу "
                    "после роддома."
                ),
                kz=(
                    "Қазақстанда 1414 нөмірі арқылы перзентханадан шықпай-ақ баланың есімін, "
                    "туу туралы куәлігін, ЖСН-ін және жәрдемақыларын ресімдейтін проактивті SMS "
                    "қызметі жұмыс істейді."
                ),
            ),
            eligibility=TrilingualText(
                en=(
                    "Triggered automatically for mothers whose phone numbers are registered in "
                    "the Mobile Citizens Database (БМГ) once the hospital logs the medical birth "
                    "record."
                ),
                ru=(
                    "Запускается автоматически для матерей, зарегистрированных в БМГ, сразу "
                    "после внесения роддомом медицинского свидетельства о рождении."
                ),
                kz=(
                    "Перзентхана туу туралы медициналық деректі енгізген соң МАБ-та тіркелген "
                    "аналарға автоматты түрде іске қосылады."
                ),
            ),
            documents_channel=TrilingualText(
                en=(
                    "Parents reply to 1414 SMS prompts with the child's full name and bank IBAN, "
                    "or submit a manual application on eGov.kz using EDS."
                ),
                ru=(
                    "Родители отвечают на SMS от 1414, указывая ФИО ребенка и IBAN счета, либо "
                    "подают стандартную заявку на портале eGov.kz с ЭЦП."
                ),
                kz=(
                    "Ата-аналар 1414-тен келген SMS-ке баланың аты-жөні мен IBAN шотын жібереді "
                    "немесе eGov.kz порталында ЭЦҚ арқылы өтініш береді."
                ),
            ),
            deadlines_sla=TrilingualText(
                en=(
                    "Birth registration must be submitted within 3 working days of birth; the "
                    "digital birth certificate appears in eGov Mobile within 2 working days."
                ),
                ru=(
                    "Заявление о рождении подается в течение 3 рабочих дней; цифровое "
                    "свидетельство о рождении появляется в eGov Mobile в течение 2 рабочих дней."
                ),
                kz=(
                    "Туу туралы өтініш 3 жұмыс күні ішінде беріледі; цифрлық туу туралы куәлік "
                    "2 жұмыс күні ішінде eGov Mobile қосымшасында қолжетімді болады."
                ),
            ),
            guarantees_terms=TrilingualText(
                en=(
                    "Primary birth registration, first paper/digital certificate, and child IIN "
                    "generation are completely free of charge (0 KZT)."
                ),
                ru=(
                    "Первичная регистрация рождения, выдача свидетельства и присвоение ИИН "
                    "новорожденному осуществляются бесплатно (0 тенге)."
                ),
                kz=(
                    "Баланың тууын алғашқы тіркеу, куәлік беру және ЖСН тағайындау толығымен "
                    "тегін (0 теңге) жүргізіледі."
                ),
            ),
            obligations_limits=TrilingualText(
                en=(
                    "Parents must respond to the proactive 1414 SMS within 3 days; otherwise the "
                    "session expires and parents apply manually via eGov.kz or PSC."
                ),
                ru=(
                    "На проактивное SMS от 1414 необходимо ответить в течение 3 дней, иначе "
                    "заявка закрывается и оформляется вручную через eGov.kz или ЦОН."
                ),
                kz=(
                    "1414-тен келген проактивті SMS-ке 3 күн ішінде жауап беру керек, әйтпесе "
                    "өтініш жабылып, eGov.kz немесе ХҚКО арқылы қолмен беріледі."
                ),
            ),
            exceptions_special=TrilingualText(
                en=(
                    "If parents are not officially married, joint paternity acknowledgment is "
                    "submitted simultaneously at the civil registry (РАГС) or via eGov joint EDS "
                    "signing."
                ),
                ru=(
                    "Если родители не состоят в зарегистрированном браке, установление отцовства "
                    "подается одновременно совместным заявлением через РАГС или eGov."
                ),
                kz=(
                    "Ата-аналар ресми некеде болмаса, әкелікті анықтау өтініші АХАТ немесе "
                    "eGov арқылы бірлескен өтінішпен бір мезгілде беріледі."
                ),
            ),
            disputes_compliance=TrilingualText(
                en=(
                    "Spelling corrections on birth certificates can be requested through the "
                    "eGov civil-registry amendment service without cancelling the assigned child "
                    "IIN."
                ),
                ru=(
                    "Исправление опечаток в свидетельстве о рождении оформляется через услугу "
                    "внесения изменений в актовые записи РАГС на eGov без смены ИИН."
                ),
                kz=(
                    "Туу туралы куәліктегі қателерді түзету баланың ЖСН-ін өзгертпей-ақ eGov "
                    "АХАТ актілік жазбаларына өзгеріс енгізу қызметі арқылы ресімделеді."
                ),
            ),
        ),
        TopicSpec(
            slug="egov06_marriage_registration",
            doc_id="kz_egov_services_2025",
            source_type="egov_service",
            article_ref="eGov-SVC-006",
            effective_date="2025-02-01",
            topic_name=TrilingualText(
                en="Marriage Registration Online Application via eGov",
                ru="Подача заявления на регистрацию брака онлайн через eGov",
                kz="eGov арқылы неке тіркеуге онлайн өтініш беру",
            ),
            core_norm=TrilingualText(
                en=(
                    "Couples entering marriage can submit a joint electronic application on "
                    "eGov.kz choosing their preferred civil registry (РАГС) office and ceremony "
                    "date."
                ),
                ru=(
                    "Жених и невеста могут подать совместное электронное заявление на "
                    "регистрацию брака на портале eGov.kz с выбором отдела РАГС и даты."
                ),
                kz=(
                    "Некеге тұрушылар eGov.kz порталында АХАТ бөлімі мен күнін таңдай отырып, "
                    "некені тіркеуге бірлескен электрондық өтініш бере алады."
                ),
            ),
            eligibility=TrilingualText(
                en=(
                    "Available online to Kazakhstan citizens aged 18+ entering their first "
                    "marriage or subsequent marriages with prior divorce recorded in the digital "
                    "registry."
                ),
                ru=(
                    "Доступно онлайн гражданам РК от 18 лет, вступающим в первый брак либо при "
                    "наличии электронной записи о расторжении предыдущего брака."
                ),
                kz=(
                    "18 жастан асқан ҚР азаматтарына алғашқы некеге немесе алдыңғы некенің "
                    "бұзылғаны электрондық базада тіркелген жағдайда онлайн қолжетімді."
                ),
            ),
            documents_channel=TrilingualText(
                en=(
                    "One applicant initiates the eGov form and pays state duty; the second "
                    "applicant must confirm the request in their eGov personal cabinet using EDS "
                    "within 48 hours."
                ),
                ru=(
                    "Один заявитель заполняет форму на eGov.kz и оплачивает пошлину, а второй "
                    "подтверждает заявление ЭЦП в личном кабинете в течение 48 часов."
                ),
                kz=(
                    "Бір өтініш беруші eGov.kz нысанын толтырып баж төлейді, ал екіншісі 48 сағат "
                    "ішінде жеке кабинетінде ЭЦҚ арқылы растауы тиіс."
                ),
            ),
            deadlines_sla=TrilingualText(
                en=(
                    "The statutory waiting period between filing and official marriage "
                    "registration is 15 calendar days."
                ),
                ru=(
                    "Установленный законодательством срок ожидания от подачи заявления до "
                    "регистрации брака составляет 15 календарных дней."
                ),
                kz=(
                    "Өтініш берген күннен бастап некені ресми тіркеуге дейінгі заңнамалық күту "
                    "мерзімі 15 күнтізбелік күнді құрайды."
                ),
            ),
            guarantees_terms=TrilingualText(
                en=(
                    "State duty for official marriage registration is 1 MCI; both spouses receive "
                    "a paper certificate at the ceremony and a digital certificate in eGov Mobile."
                ),
                ru=(
                    "Госпошлина за регистрацию брака составляет 1 МРП; супруги получают бумажное "
                    "свидетельство и цифровую версию в eGov Mobile."
                ),
                kz=(
                    "Некені тіркеуге арналған мемлекеттік баж 1 АЕК құрайды; жұбайлар қағаз "
                    "куәлік пен eGov Mobile-дағы цифрлық нұсқасын алады."
                ),
            ),
            obligations_limits=TrilingualText(
                en=(
                    "If the second applicant fails to sign within 48 hours, the online application "
                    "auto-cancels; both spouses must attend the ceremony in person with valid IDs."
                ),
                ru=(
                    "Если второй заявитель не подтвердил заявку за 48 часов, она аннулируется; "
                    "присутствие обоих супругов с удостоверениями личности на регистрации "
                    "обязательно."
                ),
                kz=(
                    "Екінші өтініш беруші 48 сағат ішінде қол қоймаса өтініш жойылады; тіркеу "
                    "рәсіміне екі жұбайдың жеке куәліктерімен келуі міндетті."
                ),
            ),
            exceptions_special=TrilingualText(
                en=(
                    "The 15-calendar-day waiting period may be shortened by the civil registry "
                    "head for valid reasons such as pregnancy, childbirth, or urgent long-term "
                    "travel."
                ),
                ru=(
                    "Срок в 15 календарных дней может быть сокращен руководителем РАГС при "
                    "наличии уважительных причин: беременность, рождение ребенка, срочный отъезд."
                ),
                kz=(
                    "Жүктілік, бала туу немесе шұғыл ұзақ сапар сияқты дәлелді себептер болса, "
                    "АХАТ басшысы 15 күнтізбелік күндік мерзімді қысқарта алады."
                ),
            ),
            disputes_compliance=TrilingualText(
                en=(
                    "Spouses changing surname upon marriage must replace their national ID card "
                    "within 30 calendar days of receiving the marriage certificate."
                ),
                ru=(
                    "Супруг, сменивший фамилию при заключении брака, обязан заменить "
                    "удостоверение личности в течение 30 календарных дней."
                ),
                kz=(
                    "Неке қию кезінде тегін өзгерткен жұбай 30 күнтізбелік күн ішінде жеке "
                    "куәлігін ауыстыруға міндетті."
                ),
            ),
        ),
        TopicSpec(
            slug="egov07_driver_license",
            doc_id="kz_egov_services_2025",
            source_type="egov_service",
            article_ref="eGov-SVC-007",
            effective_date="2025-02-01",
            topic_name=TrilingualText(
                en="Driver's License Renewal & Replacement Online",
                ru="Замена водительского удостоверения онлайн через eGov",
                kz="Жүргізуші куәлігін eGov арқылы онлайн ауыстыру",
            ),
            core_norm=TrilingualText(
                en=(
                    "Drivers can replace expiring, lost, or damaged Kazakhstan driver's licenses "
                    "online on eGov.kz and pick up the printed card at a Specialized PSC (спецЦОН)."
                ),
                ru=(
                    "Водители могут оформить замену водительского удостоверения при истечении "
                    "срока, утере или смене данных онлайн на eGov.kz с получением в спецЦОН."
                ),
                kz=(
                    "Жүргізушілер мерзімі біткен, жоғалған немесе деректері өзгерген жүргізуші "
                    "куәлігін eGov.kz арқылы онлайн ауыстырып, мамандандырылған ХҚКО-дан ала алады."
                ),
            ),
            eligibility=TrilingualText(
                en=(
                    "Available to licensed drivers replacing an existing valid or recently expired "
                    "category without adding new vehicle classes."
                ),
                ru=(
                    "Доступно владельцам действующего или просроченного водительского "
                    "удостоверения при сохранении текущих категорий без сдачи экзаменов."
                ),
                kz=(
                    "Жаңа санат қоспай, қолданыстағы немесе мерзімі өткен жүргізуші куәлігін "
                    "емтихансыз ауыстыратын жүргізушілерге қолжетімді."
                ),
            ),
            documents_channel=TrilingualText(
                en=(
                    "Requires EDS login on eGov.kz, uploaded digital portrait photo, electronic "
                    "signature scan, and medical Form 073/u (pulled automatically if expired)."
                ),
                ru=(
                    "Требуются ЭЦП на eGov.kz, загрузка цифрового фото и скана подписи, а при "
                    "замене по истечении срока — электронная медсправка формы 073/у."
                ),
                kz=(
                    "eGov.kz сайтында ЭЦҚ, цифрлық фотосурет пен қолтаңба сканері, ал мерзімі "
                    "бітуіне байланысты ауыстырғанда 073/у нысанындағы электрондық медқағаз қажет."
                ),
            ),
            deadlines_sla=TrilingualText(
                en=(
                    "Online processing takes up to 60 minutes; applicants receive an SMS "
                    "notification "
                    "to collect the card at the chosen Specialized PSC priority desk."
                ),
                ru=(
                    "Обработка заявки занимает до 60 минут; после SMS-уведомления готовое "
                    "удостоверение выдается в окне готовых документов спецЦОН."
                ),
                kz=(
                    "Өтінішті өңдеу 60 минутқа дейін созылады; SMS хабарлама келген соң дайын "
                    "куәлік мамандандырылған ХҚКО-ның арнайы терезесінен беріледі."
                ),
            ),
            guarantees_terms=TrilingualText(
                en=(
                    "State duty for issuing a new driver's license is 1.25 MCI, payable online "
                    "via the eGov Payment Gateway; the renewed license is valid for 10 years."
                ),
                ru=(
                    "Госпошлина за выдачу водительского удостоверения составляет 1.25 МРП и "
                    "оплачивается онлайн через ПШЭП; новое удостоверение действует 10 лет."
                ),
                kz=(
                    "Жүргізуші куәлігін беруге мемлекеттік баж 1.25 АЕК құрайды және онлайн "
                    "төленеді; жаңа куәлік 10 жылға жарамды."
                ),
            ),
            obligations_limits=TrilingualText(
                en=(
                    "When replacing a valid license BEFORE its expiry date (e.g., name change or "
                    "damage), medical certificate Form 073/u is NOT required."
                ),
                ru=(
                    "При замене водительского удостоверения до истечения срока его действия "
                    "(утеря, смена ФИО) медицинская справка формы 073/у не требуется."
                ),
                kz=(
                    "Жүргізуші куәлігін мерзімі біткенге дейін ауыстырғанда (жоғалту, тегін "
                    "өзгерту) 073/у нысанындағы медициналық анықтама талап етілмейді."
                ),
            ),
            exceptions_special=TrilingualText(
                en=(
                    "First-time drivers or applicants adding new license categories must pass "
                    "theoretical and practical driving exams in person at a Specialized PSC."
                ),
                ru=(
                    "Первичное получение прав или открытие новой категории требует очной сдачи "
                    "теоретического и практического экзаменов в спецЦОН."
                ),
                kz=(
                    "Алғаш рет куәлік алу немесе жаңа санат ашу мамандандырылған ХҚКО-да "
                    "теориялық және практикалық емтихандарды офлайн тапсыруды талап етеді."
                ),
            ),
            disputes_compliance=TrilingualText(
                en=(
                    "Drivers holding a digital driver's license inside eGov Mobile do not need to "
                    "carry the plastic card during domestic traffic checks within Kazakhstan."
                ),
                ru=(
                    "Наличие цифрового водительского удостоверения в eGov Mobile освобождает "
                    "граждан РК от обязанности возить пластиковый оригинал по территории страны."
                ),
                kz=(
                    "eGov Mobile қосымшасындағы цифрлық жүргізуші куәлігі ҚР аумағында пластик "
                    "түпнұсқаны өзімен бірге алып жүру міндетінен босатады."
                ),
            ),
        ),
        TopicSpec(
            slug="egov08_criminal_record",
            doc_id="kz_egov_services_2025",
            source_type="egov_service",
            article_ref="eGov-SVC-008",
            effective_date="2025-02-01",
            topic_name=TrilingualText(
                en="Certificate of No Criminal Record (Справка о несудимости)",
                ru="Справка о наличии либо отсутствии судимости через eGov",
                kz="Соттылықтың болуы не болмауы туралы анықтама (eGov)",
            ),
            core_norm=TrilingualText(
                en=(
                    "Issued by the Committee on Legal Statistics and Special Records of the "
                    "General Prosecutor's Office via eGov.kz in electronic PDF format with QR "
                    "verification."
                ),
                ru=(
                    "Выдается Комитетом по правовой статистике и специальным учетам Генеральной "
                    "прокуратуры через eGov.kz в электронном формате PDF с QR-кодом."
                ),
                kz=(
                    "ҚР Бас прокуратурасының Құқықтық статистика және арнайы есепке алу комитеті "
                    "тарапынан eGov.kz арқылы QR-коды бар PDF форматында беріледі."
                ),
            ),
            eligibility=TrilingualText(
                en=(
                    "Available to citizens and foreign nationals with a Kazakhstan IIN for "
                    "employment onboarding, visa petitions, and licensing applications."
                ),
                ru=(
                    "Доступно гражданам РК и иностранцам, имеющим ИИН, для трудоустройства, "
                    "визовых анкет, тендеров и лицензирования."
                ),
                kz=(
                    "ЖСН-і бар ҚР азаматтары мен шетелдіктерге жұмысқа орналасу, виза рәсімдеу "
                    "және лицензиялау мақсатында қолжетімді."
                ),
            ),
            documents_channel=TrilingualText(
                en=(
                    "Requested online on eGov.kz or eGov Mobile with EDS or SMS-OTP; third-party "
                    "employers may request the certificate with the candidate's SMS consent."
                ),
                ru=(
                    "Запрашивается на eGov.kz или в eGov Mobile по ЭЦП либо SMS-паролю; "
                    "работодатель может получить справку в сервисе третьих лиц с SMS-согласия "
                    "кандидата."
                ),
                kz=(
                    "eGov.kz немесе eGov Mobile арқылы ЭЦҚ не SMS-кодпен сұралады; жұмыс беруші "
                    "үміткердің SMS келісімімен үшінші тұлғалар сервисі арқылы ала алады."
                ),
            ),
            deadlines_sla=TrilingualText(
                en=(
                    "Automated online issuance completes within 10 minutes; if manual archival "
                    "verification is required, processing takes up to 5 working days."
                ),
                ru=(
                    "Автоматическая выдача онлайн занимает до 10 минут; при необходимости "
                    "дополнительной архивной проверки срок составляет до 5 рабочих дней."
                ),
                kz=(
                    "Автоматты онлайн беру 10 минутқа дейін созылады; қосымша мұрағаттық тексеру "
                    "қажет болса, мерзім 5 жұмыс күніне дейін ұзарады."
                ),
            ),
            guarantees_terms=TrilingualText(
                en=(
                    "The electronic certificate of no criminal record is issued free of charge "
                    "(0 KZT) in both Kazakh and Russian."
                ),
                ru=(
                    "Электронная справка об отсутствии судимости выдается бесплатно (0 тенге) "
                    "на казахском и русском языках."
                ),
                kz=(
                    "Соттылықтың жоқтығы туралы электрондық анықтама қазақ және орыс тілдерінде "
                    "тегін (0 теңге) беріледі."
                ),
            ),
            obligations_limits=TrilingualText(
                en=(
                    "Employers may only require a criminal-record certificate for roles where "
                    "statutory restrictions apply (education, healthcare, banking, civil service)."
                ),
                ru=(
                    "Работодатель вправе требовать справку о несудимости только для сфер с "
                    "законодательными ограничениями (образование, медицина, финансы, госслужба)."
                ),
                kz=(
                    "Жұмыс беруші соттылық туралы анықтаманы тек заңмен шектеу қойылған салалар "
                    "(білім, медицина, қаржы, мемлекеттік қызмет) үшін ғана талап ете алады."
                ),
            ),
            exceptions_special=TrilingualText(
                en=(
                    "For use abroad (foreign work visas or study), applicants request the "
                    "apostilled version via eGov's e-Apostille service with a 0.5 MCI state duty."
                ),
                ru=(
                    "Для предъявления за границей (рабочие и учебные визы) оформляется "
                    "электронный апостиль справки на eGov с госпошлиной 0.5 МРП."
                ),
                kz=(
                    "Шетелде ұсыну үшін (жұмыс не оқу визалары) eGov порталында 0.5 АЕК бажбен "
                    "анықтамаға электрондық апостиль қойылады."
                ),
            ),
            disputes_compliance=TrilingualText(
                en=(
                    "Any receiving agency can verify authenticity instantly by scanning the "
                    "embedded QR code or entering the unique document ID on egov.kz."
                ),
                ru=(
                    "Подлинность справки проверяется мгновенно по QR-коду либо по уникальному "
                    "номеру документа в сервисе проверки справок на egov.kz."
                ),
                kz=(
                    "Анықтаманың түпнұсқалығы QR-кодты сканерлеу немесе egov.kz тексеру "
                    "сервисіне бірегей нөмірді енгізу арқылы лезде тексеріледі."
                ),
            ),
        ),
        TopicSpec(
            slug="egov09_child_benefits",
            doc_id="kz_egov_services_2025",
            source_type="egov_service",
            article_ref="eGov-SVC-009",
            effective_date="2025-02-01",
            topic_name=TrilingualText(
                en="Childbirth & Childcare State Social Benefit Application",
                ru="Назначение пособий на рождение и по уходу за ребенком",
                kz="Бала тууына және күтіміне арналған әлеуметтік жәрдемақылар",
            ),
            core_norm=TrilingualText(
                en=(
                    "Parents apply online via eGov.kz or proactive 1414 SMS for the one-time "
                    "childbirth allowance and monthly childcare payments up to 1.5 years of age."
                ),
                ru=(
                    "Родители оформляют онлайн на eGov.kz или через проактивное SMS от 1414 "
                    "единовременное пособие на рождение и ежемесячные выплаты по уходу за ребенком "
                    "до 1.5 лет."
                ),
                kz=(
                    "Ата-аналар eGov.kz немесе 1414 проактивті SMS арқылы бала тууына берілетін "
                    "біржолғы жәрдемақыны және 1.5 жасқа дейінгі ай сайынғы бала күтімі төлемін "
                    "ресімдейді."
                ),
            ),
            eligibility=TrilingualText(
                en=(
                    "All resident families receive the one-time childbirth grant; employed "
                    "contributors receive 40 percent of average 24-month income from the State "
                    "Social Insurance Fund (ГФСС)."
                ),
                ru=(
                    "Единовременное пособие полагается всем семьям; работающим участникам системы "
                    "соцстрахования назначается 40 процентов от среднего дохода за 24 месяца из "
                    "ГФСС."
                ),
                kz=(
                    "Біржолғы жәрдемақы барлық отбасыларға беріледі; жұмыс істейтін әлеуметтік "
                    "сақтандыру қатысушыларына МӘСҚ-дан 24 айлық орташа табыстың 40 пайызы "
                    "төленеді."
                ),
            ),
            documents_channel=TrilingualText(
                en=(
                    "Requires only a dedicated 20-digit social bank account IBAN (protected from "
                    "debt collection) and digital birth record synced automatically via eGov."
                ),
                ru=(
                    "Требуется только 20-значный IBAN специального социального счета (защищенного "
                    "от арестов), остальные данные подтягиваются из госбаз автоматически."
                ),
                kz=(
                    "Тек өндіріп алудан қорғалған 20 таңбалы арнайы әлеуметтік шоттың IBAN нөмірі "
                    "қажет, қалған деректер мемлекеттік базалардан автоматты түрде алынады."
                ),
            ),
            deadlines_sla=TrilingualText(
                en=(
                    "Applications must be submitted within 18 months of the child's birth; "
                    "review and approval take up to 7 working days."
                ),
                ru=(
                    "Заявление необходимо подать не позднее 18 месяцев со дня рождения ребенка; "
                    "рассмотрение и назначение выплаты занимает до 7 рабочих дней."
                ),
                kz=(
                    "Өтініш бала туған күннен бастап 18 ай ішінде берілуі тиіс; қарау және "
                    "тағайындау мерзімі 7 жұмыс күніне дейін."
                ),
            ),
            guarantees_terms=TrilingualText(
                en=(
                    "One-time childbirth allowance equals 38 MCI for the first, second, or third "
                    "child and 63 MCI for the fourth and subsequent children."
                ),
                ru=(
                    "Единовременное пособие составляет 38 МРП на первого, второго и третьего "
                    "ребенка и 63 МРП на четвертого и каждого последующего ребенка."
                ),
                kz=(
                    "Біржолғы туу жәрдемақысы бірінші, екінші және үшінші балаға 38 АЕК, ал "
                    "төртінші және одан кейінгі әрбір балаға 63 АЕК құрайды."
                ),
            ),
            obligations_limits=TrilingualText(
                en=(
                    "Social benefits must be credited strictly to a special social IBAN account "
                    "which banks cannot freeze or debit for loan arrears."
                ),
                ru=(
                    "Социальные выплаты перечисляются на спецсчет, на который банкам и судебным "
                    "исполнителям запрещено налагать арест или списание по кредитам."
                ),
                kz=(
                    "Әлеуметтік төлемдер банктер мен сот орындаушыларына тыйым салуға немесе "
                    "несие бойынша есептен шығаруға болмайтын арнайы шотқа аударылады."
                ),
            ),
            exceptions_special=TrilingualText(
                en=(
                    "Non-working parents receive fixed monthly state-budget childcare allowances "
                    "scaled by birth order (5.76 to 8.90 MCI) up to 1.5 years."
                ),
                ru=(
                    "Неработающим родителям назначается фиксированное ежемесячное пособие из "
                    "бюджета от 5.76 до 8.90 МРП в зависимости от очередности ребенка до 1.5 лет."
                ),
                kz=(
                    "Жұмыс істемейтін ата-аналарға баланың ретіне қарай 1.5 жасқа дейін бюджеттен "
                    "ай сайын 5.76-дан 8.90 АЕК-ке дейін тіркелген жәрдемақы төленеді."
                ),
            ),
            disputes_compliance=TrilingualText(
                en=(
                    "Benefit calculation breakdowns and payment history can be audited in eGov "
                    "personal cabinet or contested via the State Social Insurance Fund portal."
                ),
                ru=(
                    "Детализация расчета и история выплат доступны в личном кабинете eGov; "
                    "перерасчет запрашивается через портал ГФСС или ЦОН."
                ),
                kz=(
                    "Есептеу мәліметтері мен төлем тарихы eGov жеке кабинетінде қолжетімді; "
                    "қайта есептеу МӘСҚ порталы немесе ХҚКО арқылы сұралады."
                ),
            ),
        ),
        TopicSpec(
            slug="egov10_pension_statement",
            doc_id="kz_egov_services_2025",
            source_type="egov_service",
            article_ref="eGov-SVC-010",
            effective_date="2025-02-01",
            topic_name=TrilingualText(
                en="ENPF (БЖЗҚ) Pension Contribution Statement via eGov",
                ru="Выписка о пенсионных отчислениях ЕНПФ через eGov",
                kz="БЖЗҚ зейнетақы аударымдары туралы үзінді көшірме (eGov)",
            ),
            core_norm=TrilingualText(
                en=(
                    "Citizens can retrieve verified statements of mandatory pension contributions "
                    "(ОПВ), employer mandatory contributions (ОПВР), and investment returns via "
                    "eGov.kz."
                ),
                ru=(
                    "Граждане могут мгновенно получить выписку об обязательных пенсионных взносах "
                    "(ОПВ), ОПВР и инвестиционном доходе ЕНПФ через eGov.kz или eGov Mobile."
                ),
                kz=(
                    "Азаматтар eGov.kz немесе eGov Mobile арқылы міндетті зейнетақы жарналары "
                    "(МЗЖ), ЖМЗЖ және инвестициялық табыс туралы БЖЗҚ үзіндісін лезде ала алады."
                ),
            ),
            eligibility=TrilingualText(
                en=(
                    "Available to all contributors holding an individual pension account in "
                    "Kazakhstan's Unified Accumulative Pension Fund (ЕНПФ / БЖЗҚ)."
                ),
                ru=(
                    "Доступно всем вкладчикам, имеющим индивидуальный пенсионный счет в Едином "
                    "накопительном пенсионном фонде (ЕНПФ)."
                ),
                kz=(
                    "Бірыңғай жинақтаушы зейнетақы қорында (БЖЗҚ) жеке зейнетақы шоты бар барлық "
                    "салымшыларға қолжетімді."
                ),
            ),
            documents_channel=TrilingualText(
                en=(
                    "Requested online via eGov.kz ('Pension Deductions Statement'), eGov Mobile, "
                    "or enpf.kz using EDS or QR sign-in for any chosen date interval."
                ),
                ru=(
                    "Запрашивается на eGov.kz ('Информация о поступлении и движении средств "
                    "вкладчика ЕНПФ'), в eGov Mobile или на enpf.kz за любой выбранный период."
                ),
                kz=(
                    "eGov.kz ('БЖЗҚ салымшысы қаражатының түсуі мен қозғалысы'), eGov Mobile "
                    "немесе enpf.kz арқылы кез келген кезеңге сұралады."
                ),
            ),
            deadlines_sla=TrilingualText(
                en=(
                    "Generated instantly in real time (under 2 minutes) as a digitally signed "
                    "PDF document accepted by banks, embassies, and government agencies."
                ),
                ru=(
                    "Формируется мгновенно (менее 2 минут) в виде подписанного PDF-документа, "
                    "принимаемого банками, посольствами и госорганами."
                ),
                kz=(
                    "Нақты уақыт режимінде (2 минуттан аз) банктер, елшіліктер және мемлекеттік "
                    "органдар қабылдайтын қол қойылған PDF құжат ретінде беріледі."
                ),
            ),
            guarantees_terms=TrilingualText(
                en=(
                    "Pension statements are free (0 KZT) and show whether the user's balance "
                    "exceeds the sufficiency threshold for housing or medical lump-sum withdrawals."
                ),
                ru=(
                    "Выписка бесплатна (0 тенге) и отображает сумму, доступную сверх порога "
                    "достаточности для улучшения жилищных условий или лечения."
                ),
                kz=(
                    "Үзінді көшірме тегін (0 теңге) және тұрғын үй жағдайын жақсарту не емделу "
                    "үшін жеткіліктілік шегінен асатын соманы көрсетеді."
                ),
            ),
            obligations_limits=TrilingualText(
                en=(
                    "Employees should audit their ENPF statement periodically to verify employers "
                    "remit withheld 10 percent pension contributions on time every month."
                ),
                ru=(
                    "Работникам рекомендуется регулярно проверять выписку ЕНПФ для контроля "
                    "своевременного перечисления работодателем удержанных 10 процентов ОПВ."
                ),
                kz=(
                    "Қызметкерлерге жұмыс берушінің ұсталған 10 пайыз МЗЖ-ны ай сайын уақтылы "
                    "аударуын бақылау үшін БЖЗҚ үзіндісін тұрақты тексеріп отыру ұсынылады."
                ),
            ),
            exceptions_special=TrilingualText(
                en=(
                    "Contributors may also inspect up to 50 percent of pension savings eligible "
                    "for transfer to licensed private investment portfolio managers (УИП)."
                ),
                ru=(
                    "В личном кабинете также отображается доля накоплений (до 50 процентов), "
                    "доступная для передачи частным управляющим инвестиционным портфелем (УИП)."
                ),
                kz=(
                    "Жеке кабинетте жеке инвестициялық портфельді басқарушыларға (ИПБ) беруге "
                    "болатын зейнетақы жинақтарының үлесі (50 пайызға дейін) де көрсетіледі."
                ),
            ),
            disputes_compliance=TrilingualText(
                en=(
                    "Missing monthly employer pension transfers evidenced by an ENPF statement "
                    "can be reported to state revenue authorities and labor inspectors."
                ),
                ru=(
                    "Отсутствие ежемесячных перечислений ОПВ по выписке ЕНПФ служит основанием "
                    "для жалобы в органы госдоходов и инспекцию труда."
                ),
                kz=(
                    "БЖЗҚ үзіндісінде ай сайынғы МЗЖ аударымдарының болмауы мемлекеттік кірістер "
                    "органдары мен еңбек инспекциясына шағымдануға негіз болады."
                ),
            ),
        ),
        TopicSpec(
            slug="egov11_property_form2",
            doc_id="kz_egov_services_2025",
            source_type="egov_service",
            article_ref="eGov-SVC-011",
            effective_date="2025-02-01",
            topic_name=TrilingualText(
                en="Real Estate Registered Rights & Encumbrances (Form 2 / Ф-2)",
                ru="Справка о зарегистрированных правах и обременениях на недвижимость (Ф-2)",
                kz="Жылжымайтын мүлікке тіркелген құқықтар мен ауыртпалықтар туралы анықтама (Ф-2)",
            ),
            core_norm=TrilingualText(
                en=(
                    "Form 2 (Ф-2) on eGov.kz provides official verification of property ownership, "
                    "cadastral details, mortgages, liens, and court seizures from the State Real "
                    "Estate Register."
                ),
                ru=(
                    "Справка Ф-2 на eGov.kz подтверждает право собственности, кадастровые данные, "
                    "наличие ипотеки, залогов и арестов из Государственного реестра недвижимости."
                ),
                kz=(
                    "eGov.kz порталындағы Ф-2 анықтамасы мемлекеттік тізілімнен мүлік иесін, "
                    "кадастрлық деректерді, ипотека, кепіл және тыйым салулардың бар-жоғын "
                    "растайды."
                ),
            ),
            eligibility=TrilingualText(
                en=(
                    "Issued directly to property owners, notaries, or authorized third parties "
                    "holding the owner's SMS confirmation."
                ),
                ru=(
                    "Выдается собственнику недвижимости, нотариусам либо третьим лицам "
                    "(покупателям, "
                    "банкам) при SMS-подтверждении собственника."
                ),
                kz=(
                    "Мүлік иесіне, нотариустарға немесе меншік иесінің SMS растауымен үшінші "
                    "тұлғаларға (сатып алушыларға, банктерге) беріледі."
                ),
            ),
            documents_channel=TrilingualText(
                en=(
                    "Ordered via eGov.kz ('Registered Rights / Encumbrances on Real Estate') or "
                    "eGov Mobile by selecting the owned property or entering its cadastral number."
                ),
                ru=(
                    "Заказывается на eGov.kz ('Справка о зарегистрированных правах/обременениях') "
                    "или в eGov Mobile по кадастровому номеру либо выбору объекта."
                ),
                kz=(
                    "eGov.kz ('Жылжымайтын мүлікке тіркелген құқықтар/ауыртпалықтар') немесе "
                    "eGov Mobile арқылы кадастрлық нөмір бойынша тапсырыс беріледі."
                ),
            ),
            deadlines_sla=TrilingualText(
                en=(
                    "Electronic Form 2 is generated automatically within 15 minutes in PDF format "
                    "with an authenticity QR code."
                ),
                ru=(
                    "Электронная справка Ф-2 формируется автоматически в течение 15 минут в "
                    "формате PDF с QR-кодом проверки."
                ),
                kz=(
                    "Электрондық Ф-2 анықтамасы 15 минут ішінде тексеру QR-коды бар PDF "
                    "форматында автоматты түрде дайындалады."
                ),
            ),
            guarantees_terms=TrilingualText(
                en=(
                    "Issuing Form 2 online via eGov.kz is completely free (0 KZT) and valid as "
                    "of the exact timestamp of generation."
                ),
                ru=(
                    "Получение справки Ф-2 на портале eGov.kz бесплатно (0 тенге); сведения "
                    "актуальны на точную дату и время формирования."
                ),
                kz=(
                    "eGov.kz порталында Ф-2 анықтамасын алу тегін (0 теңге); мәліметтер "
                    "қалыптастырылған нақты күн мен уақытқа жарамды."
                ),
            ),
            obligations_limits=TrilingualText(
                en=(
                    "Buyers should request a fresh Form 2 on the day of notary signing to verify "
                    "zero newly filed court seizures or undisclosed co-owners."
                ),
                ru=(
                    "Покупателям рекомендуется запрашивать свежую Ф-2 в день сделки у нотариуса "
                    "для проверки отсутствия новых арестов и скрытых сособственников."
                ),
                kz=(
                    "Сатып алушыларға жаңа тыйымдар мен жасырын тең меншік иелерінің жоқтығын "
                    "тексеру үшін нотариус мәмілесі күні жаңа Ф-2 сұрату ұсынылады."
                ),
            ),
            exceptions_special=TrilingualText(
                en=(
                    "If property rights originated before 1998 and were never digitized, owners "
                    "first file a one-time archival record entry at a PSC."
                ),
                ru=(
                    "Если правоустанавливающие документы оформлены до 1998 года и отсутствуют в "
                    "электронной базе, требуется первичная оцифровка архива через ЦОН."
                ),
                kz=(
                    "Құқық белгілейтін құжаттар 1998 жылға дейін ресімделіп, электрондық базада "
                    "болмаса, ХҚКО арқылы мұрағаттық деректерді алғашқы цифрландыру қажет."
                ),
            ),
            disputes_compliance=TrilingualText(
                en=(
                    "Discrepancies in apartment area, address, or released mortgage liens are "
                    "corrected via the eGov technical-error correction request within 3 working "
                    "days."
                ),
                ru=(
                    "Ошибки в площади, адресе или неснятом погашенном залоге исправляются через "
                    "онлайн-заявку на корректировку сведений в реестре за 3 рабочих дня."
                ),
                kz=(
                    "Пәтер ауданы, мекенжайы немесе өтелген кепілді алу бойынша қателер тізілім "
                    "деректерін түзету онлайн-өтінімі арқылы 3 жұмыс күнінде түзетіледі."
                ),
            ),
        ),
        TopicSpec(
            slug="egov12_clinic_attachment",
            doc_id="kz_egov_services_2025",
            source_type="egov_service",
            article_ref="eGov-SVC-012",
            effective_date="2025-02-01",
            topic_name=TrilingualText(
                en="Primary Healthcare Clinic (Поликлиника) Online Attachment",
                ru="Прикрепление к поликлинике (ПМСП) онлайн через eGov",
                kz="Емханаға (МСАК) eGov арқылы онлайн тіркелу",
            ),
            core_norm=TrilingualText(
                en=(
                    "Residents attach to a primary healthcare clinic (поликлиника / емхана) online "
                    "on eGov.kz to receive guaranteed free medical care (ГОБМП) and OSMS services."
                ),
                ru=(
                    "Жители РК прикрепляются к поликлинике (ПМСП) онлайн на eGov.kz для получения "
                    "гарантированной бесплатной медпомощи (ГОБМП) и услуг ОСМС."
                ),
                kz=(
                    "ҚР тұрғындары тегін медициналық көмектің кепілдік берілген көлемі (ТМККК) "
                    "мен МӘМС қызметтерін алу үшін eGov.kz арқылы емханаға онлайн тіркеледі."
                ),
            ),
            eligibility=TrilingualText(
                en=(
                    "Open to Kazakhstan citizens, kandas, permanent residents, and labor migrants "
                    "enrolled in the Mandatory Social Health Insurance (ОСМС / МӘМС) system."
                ),
                ru=(
                    "Доступно гражданам РК, кандасам, иностранцам с ВНЖ и трудовым мигрантам "
                    "ЕАЭС в рамках системы обязательного социального медстрахования (ОСМС)."
                ),
                kz=(
                    "ҚР азаматтарына, қандастарға, ықтиярхаты бар шетелдіктерге және МӘМС "
                    "жүйесіндегі ЕАЭО еңбек мигранттарына қолжетімді."
                ),
            ),
            documents_channel=TrilingualText(
                en=(
                    "Submitted via eGov.kz ('Attachment to a Primary Medical Care Organization') "
                    "choosing region, clinic, district doctor, and reason for attachment."
                ),
                ru=(
                    "Оформляется на eGov.kz ('Прикрепление к медицинской организации ПМСП') с "
                    "выбором региона, поликлиники, участкового врача и причины прикрепления."
                ),
                kz=(
                    "eGov.kz ('МСАК медициналық ұйымына тіркеу') арқылы өңірді, емхананы, "
                    "учаскелік дәрігерді және тіркелу себебін таңдау арқылы беріледі."
                ),
            ),
            deadlines_sla=TrilingualText(
                en=(
                    "The selected clinic approves or declines the online attachment request "
                    "within 1 working day; de-attachment from the prior clinic happens "
                    "automatically."
                ),
                ru=(
                    "Поликлиника рассматривает онлайн-заявку в течение 1 рабочего дня; открепление "
                    "от прежней организации происходит автоматически."
                ),
                kz=(
                    "Таңдалған емхана онлайн-өтінімді 1 жұмыс күні ішінде қарайды; бұрынғы "
                    "емханадан шығару автоматты түрде орындалады."
                ),
            ),
            guarantees_terms=TrilingualText(
                en=(
                    "Online clinic attachment is free (0 KZT) and unlocks online doctor booking, "
                    "e-prescriptions, and Damumed health-record access."
                ),
                ru=(
                    "Прикрепление бесплатно (0 тенге) и открывает онлайн-запись к врачу, "
                    "электронные рецепты и доступ к медкарте в Damumed."
                ),
                kz=(
                    "Емханаға тіркелу тегін (0 теңге) және дәрігерге онлайн жазылуға, электрондық "
                    "рецепттерге және Damumed медкартасына қол жеткізуге мүмкіндік береді."
                ),
            ),
            obligations_limits=TrilingualText(
                en=(
                    "A resident may be attached to only one primary clinic at a time; voluntary "
                    "clinic change without moving residence is permitted once per year."
                ),
                ru=(
                    "Гражданин может быть прикреплен одновременно только к одной поликлинике; "
                    "свободная смена клиники без переезда допускается 1 раз в год."
                ),
                kz=(
                    "Тұрғын бір уақытта тек бір емханаға тіркеле алады; көшпей-ақ еркін таңдау "
                    "бойынша емхананы жылына 1 рет ауыстыруға рұқсат етіледі."
                ),
            ),
            exceptions_special=TrilingualText(
                en=(
                    "During the annual Free Choice Campaign (September 15 to November 15), "
                    "approved switches take effect on January 1; moving to a new address allows "
                    "immediate switching anytime."
                ),
                ru=(
                    "В период ежегодной кампании прикрепления (15 сентября — 15 ноября) переход "
                    "действует с 1 января; при смене места жительства прикрепление доступно в "
                    "любой день."
                ),
                kz=(
                    "Жыл сайынғы еркін таңдау науқанында (15 қыркүйек – 15 қараша) ауысу 1 "
                    "қаңтардан бастап күшіне енеді; мекенжай өзгергенде кез келген күні тіркелуге "
                    "болады."
                ),
            ),
            disputes_compliance=TrilingualText(
                en=(
                    "Unjustified refusal of attachment by a territorial clinic can be appealed "
                    "through the Social Health Insurance Fund (ФСМС / ӘМСҚ) via hotline 1414 or "
                    "Qoldau 24/7."
                ),
                ru=(
                    "Необоснованный отказ в прикреплении обжалуется в Фонде социального "
                    "медстрахования (ФСМС) через приложение Qoldau 24/7 или 1414."
                ),
                kz=(
                    "Емхананың тіркеуден негізсіз бас тартуы Әлеуметтік медициналық сақтандыру "
                    "қорына (ӘМСҚ) Qoldau 24/7 қосымшасы немесе 1414 арқылы шағымдалады."
                ),
            ),
        ),
        TopicSpec(
            slug="egov13_kindergarten_queue",
            doc_id="kz_egov_services_2025",
            source_type="egov_service",
            article_ref="eGov-SVC-013",
            effective_date="2025-02-01",
            topic_name=TrilingualText(
                en="Preschool & Kindergarten Electronic Queue Registration",
                ru="Постановка ребенка в электронную очередь в детский сад",
                kz="Баланы балабақшаға электрондық кезекке қою",
            ),
            core_norm=TrilingualText(
                en=(
                    "Parents enroll preschool children in the transparent electronic kindergarten "
                    "queue via eGov.kz and regional education portals (such as Indigo) immediately "
                    "after birth registration."
                ),
                ru=(
                    "Родители ставят ребенка в единую электронную очередь в детский сад через "
                    "eGov.kz и региональные порталы (Indigo) сразу после получения ИИН ребенка."
                ),
                kz=(
                    "Ата-аналар балаға ЖСН берілгеннен кейін бірден eGov.kz және өңірлік білім "
                    "порталдары (Indigo) арқылы балабақшаның электрондық кезегіне қоя алады."
                ),
            ),
            eligibility=TrilingualText(
                en=(
                    "Available for children from birth to age 6 residing in the relevant city or "
                    "region; priority-queue status applies to defined social categories."
                ),
                ru=(
                    "Доступно для детей от рождения до 6 лет по месту проживания; первоочередное "
                    "право предусмотрено для льготных категорий семей."
                ),
                kz=(
                    "Тиісті қалада не өңірде тұратын туғаннан 6 жасқа дейінгі балаларға "
                    "қолжетімді; жеңілдікті отбасы санаттарына бірінші кезектегі құқық беріледі."
                ),
            ),
            documents_channel=TrilingualText(
                en=(
                    "Filed online with EDS on eGov.kz selecting desired kindergartens and "
                    "language of instruction (Kazakh or Russian); birth data is pulled "
                    "automatically."
                ),
                ru=(
                    "Подается онлайн с ЭЦП на eGov.kz с выбором языка обучения (казахский или "
                    "русский) и приоритетных садов; данные свидетельства подтягиваются "
                    "автоматически."
                ),
                kz=(
                    "eGov.kz порталында ЭЦҚ арқылы оқыту тілін (қазақ немесе орыс) және "
                    "балабақшаны "
                    "таңдап беріледі; туу туралы деректер автоматты жүктеледі."
                ),
            ),
            deadlines_sla=TrilingualText(
                en=(
                    "Queue placement confirmation is issued within 30 minutes; once a voucher "
                    "direction (направление) opens, parents have 3 working days to accept and 5 "
                    "working days to enroll."
                ),
                ru=(
                    "Постановка в очередь подтверждается за 30 минут; после получения направления "
                    "у родителей есть 3 рабочих дня на подтверждение и 5 рабочих дней на "
                    "зачисление."
                ),
                kz=(
                    "Кезекке қою 30 минут ішінде расталады; жолдама ашылған соң ата-аналарда "
                    "растауға 3 жұмыс күні және құжат тапсыруға 5 жұмыс күні бар."
                ),
            ),
            guarantees_terms=TrilingualText(
                en=(
                    "Electronic queue registration is free (0 KZT) and grants access to both "
                    "municipal kindergartens and state-subsidized private preschools."
                ),
                ru=(
                    "Регистрация в очереди бесплатна (0 тенге) и позволяет получить место как в "
                    "государственном, так и в частном детском саду с госзаказом."
                ),
                kz=(
                    "Электрондық кезекке тіркелу тегін (0 теңге) және мемлекеттік балабақшамен "
                    "қатар мемлекеттік тапсырысы бар жеке балабақшаларға жолдама береді."
                ),
            ),
            obligations_limits=TrilingualText(
                en=(
                    "Missing the 5-working-day enrollment deadline after issuing a voucher "
                    "cancels the voucher and places the application into a temporary stop-list."
                ),
                ru=(
                    "Пропуск 5-дневного срока оформления договора после выдачи направления "
                    "аннулирует направление и переводит заявку в стоп-лист."
                ),
                kz=(
                    "Жолдама берілгеннен кейін 5 жұмыс күні ішінде шарт жасамау жолдаманы жойып, "
                    "өтінімді уақытша стоп-параққа ауыстырады."
                ),
            ),
            exceptions_special=TrilingualText(
                en=(
                    "Children of military personnel, special-state-agency staff, teachers, and "
                    "large families (4+ children) receive statutory priority or preferential queue "
                    "ratios."
                ),
                ru=(
                    "Дети военнослужащих, сотрудников спецорганов, педагогов и многодетных семей "
                    "имеют установленный приоритет распределения мест."
                ),
                kz=(
                    "Әскери қызметшілердің, арнайы орган қызметкерлерінің, педагогтер мен "
                    "көпбалалы "
                    "отбасылардың балалары орын бөлуде басымдыққа ие."
                ),
            ),
            disputes_compliance=TrilingualText(
                en=(
                    "Queue movement logs are publicly auditable by child IIN; suspected queue "
                    "irregularities are escalated to the municipal Department of Education."
                ),
                ru=(
                    "Движение очереди прозрачно отслеживается по ИИН ребенка; спорные вопросы "
                    "рассматриваются городским Управлением образования."
                ),
                kz=(
                    "Кезек қозғалысы баланың ЖСН-і бойынша ашық бақыланады; даулы жағдайлар "
                    "қалалық Білім басқармасымен қаралады."
                ),
            ),
        ),
        TopicSpec(
            slug="egov14_vehicle_reregistration",
            doc_id="kz_egov_services_2025",
            source_type="egov_service",
            article_ref="eGov-SVC-014",
            effective_date="2025-02-01",
            topic_name=TrilingualText(
                en="Online Vehicle Sale & Re-Registration via eGov / Banking Apps",
                ru="Онлайн-переоформление автомобиля через eGov и банковские приложения",
                kz="Автокөлікті eGov және банк қосымшалары арқылы онлайн қайта тіркеу",
            ),
            core_norm=TrilingualText(
                en=(
                    "Private sellers and buyers can complete passenger-vehicle ownership transfer "
                    "and registration online without visiting a Specialized PSC for contract "
                    "signing."
                ),
                ru=(
                    "Физические лица могут полностью переоформить легковой автомобиль онлайн "
                    "без визита в спецЦОН для подписания договора купли-продажи."
                ),
                kz=(
                    "Жеке тұлғалар сатып алу-сату шартына қол қою үшін мамандандырылған ХҚКО-ға "
                    "бармай-ақ жеңіл автокөлікті толығымен онлайн қайта тіркей алады."
                ),
            ),
            eligibility=TrilingualText(
                en=(
                    "Applies to Kazakhstan-registered vehicles free of bank pledges, court "
                    "seizures, and unpaid administrative traffic fines."
                ),
                ru=(
                    "Доступно для автомобилей на учете в РК при отсутствии банковских залогов, "
                    "арестов и неоплаченных административных штрафов."
                ),
                kz=(
                    "Банк кепілі, тыйым салу және төленбеген әкімшілік айыппұлдары жоқ ҚР-да "
                    "тіркелген автокөліктерге қолданылады."
                ),
            ),
            documents_channel=TrilingualText(
                en=(
                    "Seller initiates the deal on eGov.kz or a partner banking app, system runs "
                    "automated lien/fine checks, and both parties sign the electronic sale "
                    "contract via EDS."
                ),
                ru=(
                    "Продавец инициирует сделку на eGov.kz или в приложении банка, система "
                    "автоматически проверяет обременения и штрафы, обе стороны подписывают договор "
                    "ЭЦП."
                ),
                kz=(
                    "Сатушы eGov.kz немесе банк қосымшасында мәмілені бастайды, жүйе ауыртпалық "
                    "пен айыппұлдарды автоматты тексеріп, екі тарап ЭЦҚ-мен қол қояды."
                ),
            ),
            deadlines_sla=TrilingualText(
                en=(
                    "Digital registration certificate (СРТС) updates within 1-2 hours; physical "
                    "registration card and new license plates are picked up at Specialized PSC or "
                    "delivered by courier."
                ),
                ru=(
                    "Цифровой техпаспорт (СРТС) обновляется за 1–2 часа; пластиковый СРТС и "
                    "госномера выдаются в спецЦОН либо доставляются курьером."
                ),
                kz=(
                    "Цифрлық техпаспорт (КҚТК) 1–2 сағатта жаңарады; пластик куәлік пен "
                    "мемлекеттік нөмірлер мамандандырылған ХҚКО-дан беріледі не курьермен "
                    "жеткізіледі."
                ),
            ),
            guarantees_terms=TrilingualText(
                en=(
                    "Standard state duties include 0.25 MCI registration fee, 1.25 MCI for the "
                    "registration certificate (СРТС), and 2.8 MCI if new license plates are issued."
                ),
                ru=(
                    "Стандартные сборы: 0.25 МРП регистрационный сбор, 1.25 МРП за бланк СРТС "
                    "и 2.8 МРП при выдаче новых государственных номерных знаков."
                ),
                kz=(
                    "Стандартты төлемдер: 0.25 АЕК тіркеу алымы, КҚТК бланкісіне 1.25 АЕК және "
                    "жаңа мемлекеттік нөмірлер алғанда 2.8 АЕК."
                ),
            ),
            obligations_limits=TrilingualText(
                en=(
                    "Unpaid traffic fines or outstanding vehicle obligations block online approval "
                    "until cleared; the buyer must obtain valid compulsory motor liability "
                    "insurance (ОГПО)."
                ),
                ru=(
                    "Неоплаченные штрафы ПДД и залоги блокируют завершение сделки; новый владелец "
                    "обязан оформить полис обязательного автострахования (ОГПО)."
                ),
                kz=(
                    "Төленбеген жол айыппұлдары мен кепілдер мәмілені бұғаттайды; жаңа иесі "
                    "міндетті автосақтандыру полисін (МСАҚ) ресімдеуі тиіс."
                ),
            ),
            exceptions_special=TrilingualText(
                en=(
                    "VIP license plates owned by the seller may be retained in storage at the "
                    "Specialized PSC for up to 6 months for transfer to a new vehicle."
                ),
                ru=(
                    "Госномера повышенного спроса (VIP) продавец может сдать на хранение в "
                    "спецЦОН сроком до 6 месяцев для переноса на другой автомобиль."
                ),
                kz=(
                    "Жоғары сұраныстағы VIP мемлекеттік нөмірлерді сатушы басқа көлікке ауыстыру "
                    "үшін мамандандырылған ХҚКО-да 6 айға дейін сақтауға қалдыра алады."
                ),
            ),
            disputes_compliance=TrilingualText(
                en=(
                    "If a seller transfers a vehicle informally without re-registration, fines "
                    "and obligations remain legally assigned to the registered owner until "
                    "official deregistration."
                ),
                ru=(
                    "Передача авто 'по доверенности' без переоформления оставляет ответственность "
                    "по штрафам за прежним владельцем до официального снятия с учета."
                ),
                kz=(
                    "Автокөлікті қайта тіркемей сенімхатпен беру ресми есептен шығарылғанға дейін "
                    "айыппұлдар мен жауапкершілікті бұрынғы иесінде қалдырады."
                ),
            ),
        ),
        TopicSpec(
            slug="egov15_e_apostille",
            doc_id="kz_egov_services_2025",
            source_type="egov_service",
            article_ref="eGov-SVC-015",
            effective_date="2025-02-01",
            topic_name=TrilingualText(
                en="Electronic Apostille (e-Apostille) of Official Documents via eGov",
                ru="Электронный апостиль (e-Apostille) официальных документов через eGov",
                kz="eGov арқылы ресми құжаттарға электрондық апостиль (e-Apostille) қою",
            ),
            core_norm=TrilingualText(
                en=(
                    "Kazakhstan issues Hague Convention e-Apostille stamps online via eGov.kz "
                    "for education diplomas, civil-registry acts, judicial documents, and "
                    "criminal-record certificates."
                ),
                ru=(
                    "Казахстан оформляет электронный апостиль (Гаагская конвенция) на eGov.kz "
                    "для дипломов, актов РАГС, судебных решений и справок о несудимости."
                ),
                kz=(
                    "Қазақстан Гаага конвенциясы аясында дипломдарға, АХАТ актілеріне, сот "
                    "шешімдеріне және соттылық анықтамаларына eGov.kz арқылы e-Apostille береді."
                ),
            ),
            eligibility=TrilingualText(
                en=(
                    "Available to citizens and former residents submitting Kazakhstan public "
                    "documents to foreign countries that are parties to the 1961 Hague Apostille "
                    "Convention."
                ),
                ru=(
                    "Доступно гражданам и резидентам для предъявления официальных документов РК "
                    "в странах — участницах Гаагской конвенции 1961 года."
                ),
                kz=(
                    "ҚР ресми құжаттарын 1961 жылғы Гаага конвенциясына қатысушы шетелдерде "
                    "ұсынатын азаматтар мен бұрынғы тұрғындарға қолжетімді."
                ),
            ),
            documents_channel=TrilingualText(
                en=(
                    "Applicant selects the competent ministry (Justice, Education, Prosecutor, "
                    "or Archives) on eGov.kz, attaches high-resolution PDF scans, and signs with "
                    "EDS."
                ),
                ru=(
                    "На eGov.kz выбирается уполномоченный орган (Минюст, МОН/МНВО, прокуратура "
                    "или архив), загружается скан документа и заявка подписывается ЭЦП."
                ),
                kz=(
                    "eGov.kz сайтында уәкілетті орган (Әділет, Білім/Ғылым, прокуратура немесе "
                    "мұрағат) таңдалып, құжаттың сканерленген көшірмесі ЭЦҚ-мен жіберіледі."
                ),
            ),
            deadlines_sla=TrilingualText(
                en=(
                    "Electronic apostille processing takes 2 working days for Prosecutor/Justice "
                    "records and up to 5 working days (or 15 days if archival verification is "
                    "needed) for education diplomas."
                ),
                ru=(
                    "Срок оформления e-Apostille — 2 рабочих дня для справок и органов юстиции, "
                    "и до 5 рабочих дней (до 15 дней при архивном запросе) для документов об "
                    "образовании."
                ),
                kz=(
                    "e-Apostille ресімдеу мерзімі анықтамалар мен әділет органдары үшін 2 жұмыс "
                    "күні, ал білім құжаттары үшін 5 жұмыс күніне дейін (мұрағат сұрауымен 15 "
                    "күнге дейін)."
                ),
            ),
            guarantees_terms=TrilingualText(
                en=(
                    "State duty for each apostilled document is 0.5 MCI payable online; every "
                    "e-Apostille carries an online verification code in the national e-Register."
                ),
                ru=(
                    "Госпошлина составляет 0.5 МРП за каждый документ с онлайн-оплатой; каждый "
                    "e-Apostille проверяется иностранным органом в онлайн-реестре."
                ),
                kz=(
                    "Әр құжатқа мемлекеттік баж 0.5 АЕК құрайды; әрбір e-Apostille шетелдік "
                    "органдармен ұлттық электрондық тізілімде онлайн тексеріледі."
                ),
            ),
            obligations_limits=TrilingualText(
                en=(
                    "Laminated, damaged, or illegible original diplomas cannot be apostilled "
                    "and require issuing a duplicate before applying."
                ),
                ru=(
                    "Ламинированные, поврежденные или нечитаемые оригиналы не подлежат "
                    "апостилированию — предварительно необходимо получить дубликат."
                ),
                kz=(
                    "Ламинатталған, бүлінген немесе оқылмайтын түпнұсқаларға апостиль "
                    "қойылмайды — алдымен телнұсқа алу қажет."
                ),
            ),
            exceptions_special=TrilingualText(
                en=(
                    "For destination countries outside the Hague Convention (such as the UAE "
                    "or Canada prior to accession), consular legalization via MFA replaces "
                    "apostille."
                ),
                ru=(
                    "Для стран, не входящих в Гаагскую конвенцию (например, ОАЭ), вместо "
                    "апостиля проводится консульская легализация через МИД РК."
                ),
                kz=(
                    "Гаага конвенциясына кірмейтін елдер (мысалы, БАӘ) үшін апостиль орнына "
                    "ҚР СІМ арқылы консулдық заңдастыру жүргізіледі."
                ),
            ),
            disputes_compliance=TrilingualText(
                en=(
                    "Refusals specify exact missing signatures or university archive mismatches "
                    "so applicants can resubmit without repaying valid unused receipts where "
                    "permitted."
                ),
                ru=(
                    "Мотивированный отказ указывает точную причину (несоответствие подписи или "
                    "данных вуза) для устранения и повторной подачи заявки."
                ),
                kz=(
                    "Дәлелді бас тартуда нақты себебі (қолдың немесе ЖОО дерегінің сәйкессіздігі) "
                    "көрсетіліп, түзетуден кейін қайта тапсыруға мүмкіндік беріледі."
                ),
            ),
        ),
    ]


def _astana_hub_topics() -> list[TopicSpec]:
    return [
        TopicSpec(
            slug="ah01_eligibility",
            doc_id="astana_hub_guides_2025",
            source_type="astana_hub",
            article_ref="AH-GUIDE-001",
            effective_date="2025-03-01",
            topic_name=TrilingualText(
                en="Astana Hub Participant Eligibility & Priority ICT Activities",
                ru="Критерии участника Astana Hub и приоритетные виды ИКТ-деятельности",
                kz="Astana Hub қатысушысына қойылатын талаптар және басым АКТ түрлері",
            ),
            core_norm=TrilingualText(
                en=(
                    "To become an Astana Hub participant, a company must be a "
                    "Kazakhstan-registered "
                    "legal entity (e.g., LLP/ТОО) generating revenue strictly from the official "
                    "List "
                    "of Priority Activities in Information and Communication Technologies (ICT)."
                ),
                ru=(
                    "Участником Astana Hub может стать юридическое лицо РК (например, ТОО), "
                    "получающее доход исключительно от утвержденного Перечня приоритетных видов "
                    "деятельности в сфере ИКТ."
                ),
                kz=(
                    "Astana Hub қатысушысы болу үшін компания ҚР-да тіркелген заңды тұлға "
                    "(мысалы, ЖШС) болып, табысын тек бекітілген басым АКТ қызмет түрлерінен алуы "
                    "тиіс."
                ),
            ),
            eligibility=TrilingualText(
                en=(
                    "Approved ICT domains include software development, SaaS, AI/ML platforms, "
                    "cybersecurity, cloud/data-center hosting, GameDev, EdTech/FinTech "
                    "engineering, "
                    "robotics, and R&D; both resident (on-campus) and extraterritorial companies "
                    "across Kazakhstan qualify."
                ),
                ru=(
                    "В перечень входят разработка ПО, SaaS, ИИ/ML, кибербезопасность, облачные "
                    "сервисы, GameDev, робототехника и НИОКР; участвовать можно экстерриториально "
                    "из любого города Казахстана."
                ),
                kz=(
                    "Басым тізімге БҚ әзірлеу, SaaS, ЖИ/ML, киберқауіпсіздік, бұлтты сервистер, "
                    "GameDev, робототехника және ҒЗТКЖ кіреді; Қазақстанның кез келген қаласынан "
                    "экстерриториалды қатысуға болады."
                ),
            ),
            documents_channel=TrilingualText(
                en=(
                    "Applicants submit charter documents, business plan describing their "
                    "proprietary "
                    "IT product/service, financial forecast, and team profiles via astanahub.com."
                ),
                ru=(
                    "Через портал astanahub.com подаются учредительные документы, бизнес-план "
                    "ИТ-проекта, финансовая модель и сведения о команде разработчиков."
                ),
                kz=(
                    "astanahub.com порталы арқылы құрылтай құжаттары, IT-жобаның бизнес-жоспары, "
                    "қаржылық болжам және әзірлеушілер командасы туралы мәліметтер тапсырылады."
                ),
            ),
            deadlines_sla=TrilingualText(
                en=(
                    "Legal entities may apply immediately after registration in Kazakhstan; "
                    "extraterritorial participation does not require leasing physical office space "
                    "in Astana."
                ),
                ru=(
                    "Подать заявку можно сразу после регистрации ТОО; экстерриториальный статус "
                    "не обязывает арендовать физический офис на территории технопарка в Астане."
                ),
                kz=(
                    "Өтінімді ЖШС тіркелгеннен кейін бірден беруге болады; экстерриториалды "
                    "мәртебе Астанадағы технопарктен физикалық кеңсе жалдауды міндеттемейді."
                ),
            ),
            guarantees_terms=TrilingualText(
                en=(
                    "Registered participants gain access to Astana Hub's statutory fiscal regime, "
                    "simplified foreign IT hiring, investor matchmaking, and partner cloud credits."
                ),
                ru=(
                    "Участники получают доступ к специальному преференциальному режиму Astana Hub, "
                    "упрощенному найму иностранных ИТ-специалистов, акселераторам и облачным "
                    "грантам."
                ),
                kz=(
                    "Қатысушылар Astana Hub арнайы преференциялық режиміне, шетелдік IT-мамандарды "
                    "жеңілдетілген жалдауға, акселераторлар мен бұлтты гранттарға қол жеткізеді."
                ),
            ),
            obligations_limits=TrilingualText(
                en=(
                    "Sole proprietors (ИП), subsoil users, state-owned enterprises (>50% state "
                    "share), and pure hardware/software resellers without own development are "
                    "ineligible."
                ),
                ru=(
                    "ИП, недропользователи, госкомпании (доля государства свыше 50 процентов) и "
                    "простые реселлеры чужого ПО/оборудования без собственной разработки не "
                    "допускаются."
                ),
                kz=(
                    "ЖК, жер қойнауын пайдаланушылар, мемлекет үлесі 50 пайыздан асатын "
                    "компаниялар "
                    "және өз әзірлемесі жоқ БҚ/жабдық қайта сатушылары қатыса алмайды."
                ),
            ),
            exceptions_special=TrilingualText(
                en=(
                    "Foreign-founded startups may register a 100 percent foreign-owned Kazakhstan "
                    "LLP (or AIFC company where eligible) to apply for Astana Hub participant "
                    "status."
                ),
                ru=(
                    "Иностранные фаундеры вправе учредить ТОО со 100-процентным иностранным "
                    "участием в РК и подать заявку на статус участника Astana Hub."
                ),
                kz=(
                    "Шетелдік негізін қалаушылар ҚР-да 100 пайыз шетелдік қатысуы бар ЖШС "
                    "құрып, Astana Hub қатысушысы мәртебесіне өтінім бере алады."
                ),
            ),
            disputes_compliance=TrilingualText(
                en=(
                    "Companies operating mixed activities must spin off non-ICT lines into a "
                    "separate legal entity before joining to preserve strict 100% "
                    "priority-activity compliance."
                ),
                ru=(
                    "Компании со смешанной деятельностью обязаны выделить непрофильные направления "
                    "в отдельное юрлицо до вступления для соблюдения чистоты ИКТ-выручки."
                ),
                kz=(
                    "Аралас қызметі бар компаниялар АКТ табысының тазалығын сақтау үшін "
                    "бейіндік емес бағыттарды кірмес бұрын бөлек заңды тұлғаға бөлуі тиіс."
                ),
            ),
        ),
        TopicSpec(
            slug="ah02_registration_workflow",
            doc_id="astana_hub_guides_2025",
            source_type="astana_hub",
            article_ref="AH-GUIDE-002",
            effective_date="2025-03-01",
            topic_name=TrilingualText(
                en="Online Registration & Expert Commission Review Workflow",
                ru="Процедура регистрации и рассмотрение заявки Экспертной комиссией",
                kz="Онлайн тіркеу және Сараптама комиссиясының қарау тәртібі",
            ),
            core_norm=TrilingualText(
                en=(
                    "Participant admission runs fully online via astanahub.com through two "
                    "stages: formal document completeness check by Hub staff and technical "
                    "evaluation "
                    "by the independent Expert Commission."
                ),
                ru=(
                    "Прием участников проходит полностью онлайн на astanahub.com в два этапа: "
                    "формальная проверка полноты пакета документов и оценка проекта Экспертной "
                    "комиссией."
                ),
                kz=(
                    "Қатысушыларды қабылдау astanahub.com сайтында екі кезеңмен толығымен онлайн "
                    "өтеді: құжаттардың толықтығын тексеру және Сараптама комиссиясының бағалауы."
                ),
            ),
            eligibility=TrilingualText(
                en=(
                    "Every applicant must present a coherent technical architecture, verifiable "
                    "ICT product roadmap, and alignment with one of the approved priority activity "
                    "codes."
                ),
                ru=(
                    "Заявитель должен представить описание технической архитектуры, дорожную "
                    "карту ИТ-продукта и четкое соответствие утвержденному коду приоритетной "
                    "деятельности."
                ),
                kz=(
                    "Өтініш беруші техникалық архитектура сипаттамасын, IT-өнімнің жол картасын "
                    "және бекітілген басым қызмет кодына нақты сәйкестігін ұсынуы тиіс."
                ),
            ),
            documents_channel=TrilingualText(
                en=(
                    "Package includes company registration certificate, charter, business plan, "
                    "non-arrears verification, and executive authorization signed electronically "
                    "via EDS."
                ),
                ru=(
                    "Пакет включает справку о госрегистрации, устав, бизнес-план, отсутствие "
                    "задолженностей и подписание заявки электронной цифровой подписью первого "
                    "руководителя."
                ),
                kz=(
                    "Пакетке мемлекеттік тіркеу анықтамасы, жарғы, бизнес-жоспар, берешектің "
                    "жоқтығын растау және бірінші басшының ЭЦҚ қолы кіреді."
                ),
            ),
            deadlines_sla=TrilingualText(
                en=(
                    "Initial completeness screening takes up to 5 working days, followed by "
                    "Expert Commission review within 10 to 15 working days (approx. 15-20 working "
                    "days total)."
                ),
                ru=(
                    "Первичная проверка комплектности занимает до 5 рабочих дней, рассмотрение "
                    "Экспертной комиссией — до 10–15 рабочих дней (итого около 15–20 рабочих дней)."
                ),
                kz=(
                    "Құжаттарды бастапқы тексеру 5 жұмыс күніне дейін, ал Сараптама комиссиясының "
                    "қарауы 10–15 жұмыс күніне дейін (жиынтығы 15–20 жұмыс күні) созылады."
                ),
            ),
            guarantees_terms=TrilingualText(
                en=(
                    "Upon approval, the participant signs the standard Conditions Agreement with "
                    "Astana Hub and receives a digital Participant Certificate with a unique "
                    "registry number."
                ),
                ru=(
                    "После одобрения компания подписывает договор об условиях деятельности и "
                    "получает электронное Свидетельство участника Astana Hub с реестровым номером."
                ),
                kz=(
                    "Мақұлданғаннан кейін компания қызмет шарттары туралы келісімге қол қойып, "
                    "бірегей тізілім нөмірі бар электрондық Қатысушы куәлігін алады."
                ),
            ),
            obligations_limits=TrilingualText(
                en=(
                    "Participants pay a quarterly service fee equal to 1 percent of quarterly "
                    "revenue (zero fee when quarterly revenue is 0 KZT) under the Conditions "
                    "Agreement."
                ),
                ru=(
                    "Участники оплачивают ежеквартальный сервисный сбор в размере 1 процента от "
                    "квартального дохода (0 тенге при отсутствии выручки) согласно договору."
                ),
                kz=(
                    "Қатысушылар келісімшартқа сәйкес тоқсандық кірісінің 1 пайызы мөлшерінде "
                    "сервистік алым төлейді (кіріс болмаса 0 теңге)."
                ),
            ),
            exceptions_special=TrilingualText(
                en=(
                    "Applicants requested to clarify technical scope during screening receive a "
                    "revision window without losing their queue slot before Expert Commission "
                    "voting."
                ),
                ru=(
                    "При замечаниях на этапе формальной проверки заявителю предоставляется окно "
                    "для доработки бизнес-плана до вынесения на голосование Экспертной комиссии."
                ),
                kz=(
                    "Бастапқы тексеруде ескертулер болса, өтініш берушіге Сараптама комиссиясының "
                    "дауыс беруіне дейін бизнес-жоспарды пысықтау уақыты беріледі."
                ),
            ),
            disputes_compliance=TrilingualText(
                en=(
                    "Rejected applicants receive written technical feedback from the Commission "
                    "and may re-apply once the product scope and priority-activity alignment are "
                    "corrected."
                ),
                ru=(
                    "При отказе комиссия направляет письменные замечания; компания вправе подать "
                    "повторную заявку после устранения несоответствий."
                ),
                kz=(
                    "Бас тартылған жағдайда комиссия жазбаша ескертулер жолдайды; компания "
                    "сәйкессіздіктерді жойған соң қайта өтінім бере алады."
                ),
            ),
        ),
        TopicSpec(
            slug="ah03_preferences_overview",
            doc_id="astana_hub_guides_2025",
            source_type="astana_hub",
            article_ref="AH-GUIDE-003",
            effective_date="2025-03-01",
            topic_name=TrilingualText(
                en="Astana Hub Statutory Preferences & Eligibility Overview",
                ru="Обзор преференциального режима участников Astana Hub",
                kz="Astana Hub қатысушыларының преференциялық режиміне шолу",
            ),
            core_norm=TrilingualText(
                en=(
                    "Active Astana Hub participants qualify for a statutory special preferential "
                    "regime designed to accelerate Kazakhstan's ICT ecosystem (high-level guide; "
                    "consult licensed legal counsel for binding statutory interpretation)."
                ),
                ru=(
                    "Действующие участники Astana Hub пользуются специальным преференциальным "
                    "режимом для развития ИКТ-сектора (справочный обзор; не является юридической "
                    "консультацией)."
                ),
                kz=(
                    "Қолданыстағы Astana Hub қатысушылары АКТ секторын дамытуға арналған арнайы "
                    "преференциялық режимді пайдаланады (анықтамалық шолу; заңгерлік кеңес емес)."
                ),
            ),
            eligibility=TrilingualText(
                en=(
                    "Preferences apply strictly from the date the Participant Certificate is "
                    "registered and only to income generated from approved priority ICT activities."
                ),
                ru=(
                    "Преференции действуют строго с даты выдачи Свидетельства участника и "
                    "распространяются исключительно на доходы от утвержденных приоритетных "
                    "ИКТ-услуг."
                ),
                kz=(
                    "Преференциялар тек Қатысушы куәлігі берілген күннен бастап және тек "
                    "бекітілген басым АКТ қызметтерінен түскен табыстарға ғана қолданылады."
                ),
            ),
            documents_channel=TrilingualText(
                en=(
                    "Participants must keep active registry status, separate accounting ledgers "
                    "for priority ICT revenue, and verifiable contracts/acts of rendered IT "
                    "services."
                ),
                ru=(
                    "Участник обязан поддерживать активный статус в реестре, вести раздельный "
                    "учет ИКТ-выручки и хранить договоры и акты выполненных ИТ-услуг."
                ),
                kz=(
                    "Қатысушы тізілімдегі белсенді мәртебесін сақтауға, АКТ кірістерін бөлек "
                    "есепке алуға және IT-қызметтердің шарттары мен актілерін сақтауға міндетті."
                ),
            ),
            deadlines_sla=TrilingualText(
                en=(
                    "The statutory special Hub regime is established long-term (scheduled through "
                    "January 1, 2029 under current legislation) subject to ongoing participant "
                    "compliance."
                ),
                ru=(
                    "Специальный режим технопарка закреплен законодательно на долгосрочный "
                    "период (до 1 января 2029 года) при условии соблюдения правил участника."
                ),
                kz=(
                    "Технопарктің арнайы режимі қатысушы қағидаларын сақтау шартымен ұзақ "
                    "мерзімге (2029 жылғы 1 қаңтарға дейін) заңнамамен бекітілген."
                ),
            ),
            guarantees_terms=TrilingualText(
                en=(
                    "Key statutory incentives historically encompass corporate income, VAT on "
                    "priority ICT sales, and payroll-burden relief for participant staff, "
                    "alongside "
                    "zero-fee digital Hub community infrastructure."
                ),
                ru=(
                    "Ключевые льготы режима включают преференции по корпоративным, оборотным и "
                    "зарплатным обязательствам в рамках ИКТ-деятельности плюс инфраструктурную "
                    "поддержку."
                ),
                kz=(
                    "Негізгі жеңілдіктер АКТ қызметі аясындағы корпоративтік, айналымдық және "
                    "еңбекақы жүктемесі бойынша преференцияларды және инфрақұрылымдық қолдауды "
                    "қамтиды."
                ),
            ),
            obligations_limits=TrilingualText(
                en=(
                    "Generating revenue from non-priority trading, consulting outside IT, or "
                    "subcontracting core development without substance violates Hub eligibility "
                    "rules."
                ),
                ru=(
                    "Получение выручки от непрофильной торговли, не-ИТ консалтинга или "
                    "отсутствие реальной команды разработки нарушает правила режима Astana Hub."
                ),
                kz=(
                    "Бейіндік емес саудадан, IT-ге жатпайтын консалтингтен табыс алу немесе "
                    "нақты әзірлеуші команданың болмауы Astana Hub талаптарын бұзады."
                ),
            ),
            exceptions_special=TrilingualText(
                en=(
                    "Passive bank-deposit interest or currency-exchange gains require separate "
                    "accounting treatment outside priority ICT operating preferences."
                ),
                ru=(
                    "Пассивные доходы (например, проценты по депозитам или курсовая разница) "
                    "учитываются отдельно от льготируемой операционной ИКТ-выручки."
                ),
                kz=(
                    "Пассивті табыстар (мысалы, депозит пайыздары немесе бағамдық айырма) "
                    "жеңілдікті операциялық АКТ табысынан бөлек есепке алынады."
                ),
            ),
            disputes_compliance=TrilingualText(
                en=(
                    "Loss of participant certificate terminates preferential eligibility from "
                    "the date of breach; companies should run quarterly internal compliance checks."
                ),
                ru=(
                    "Аннулирование свидетельства прекращает право на преференции с даты "
                    "нарушения; компаниям рекомендуется проводить ежеквартальный внутренний аудит."
                ),
                kz=(
                    "Куәліктің күшін жою бұзушылық болған күннен бастап преференция құқығын "
                    "тоқтатады; компанияларға тоқсан сайын ішкі комплаенс-тексеру өткізу ұсынылады."
                ),
            ),
        ),
        TopicSpec(
            slug="ah04_tech_visa",
            doc_id="astana_hub_guides_2025",
            source_type="astana_hub",
            article_ref="AH-GUIDE-004",
            effective_date="2025-03-01",
            topic_name=TrilingualText(
                en="Tech Visa, C3 Work Visa & C5 / A5 Founder Visa Guidance",
                ru="Визовая поддержка Astana Hub: Tech Visa, C3, C5 и A5",
                kz="Astana Hub визалық қолдауы: Tech Visa, C3, C5 және A5",
            ),
            core_norm=TrilingualText(
                en=(
                    "Astana Hub provides streamlined migration support including C3 work visas "
                    "(up to 5 years for participant employees), C5 business-immigrant visas for "
                    "foreign startup founders, and the Neo Nomad / Digital Nomad / Tech Visa "
                    "pathways."
                ),
                ru=(
                    "Astana Hub обеспечивает упрощенную визовую поддержку: рабочие визы C3 "
                    "(до 5 лет для сотрудников участников), визы бизнес-иммигранта C5 для "
                    "фаундеров "
                    "и программы Tech Visa / Digital Nomad."
                ),
                kz=(
                    "Astana Hub жеңілдетілген визалық қолдау көрсетеді: қатысушы қызметкерлеріне "
                    "C3 жұмыс визасы (5 жылға дейін), негізін қалаушыларға C5 бизнес-иммигрант "
                    "визасы және Tech Visa / Digital Nomad бағдарламалары."
                ),
            ),
            eligibility=TrilingualText(
                en=(
                    "C3 work visas cover foreign engineers, product leads, and executives hired "
                    "by active Astana Hub participants; C5 visas target foreign nationals "
                    "establishing a Kazakhstan LLP."
                ),
                ru=(
                    "Визы C3 доступны иностранным инженерам, продактам и руководителям компаний-"
                    "участников Astana Hub; визы C5 предназначены для иностранцев, открывающих ТОО "
                    "в РК."
                ),
                kz=(
                    "C3 визалары Astana Hub қатысушылары жалдаған шетелдік инженерлер мен "
                    "басшыларға, ал C5 визалары ҚР-да ЖШС ашатын шетелдік негізін қалаушыларға "
                    "арналған."
                ),
            ),
            documents_channel=TrilingualText(
                en=(
                    "Host participants file visa-support letters through the Astana Hub digital "
                    "visa desk and the vmp.gov.kz migration portal with passport scan and labor "
                    "contract."
                ),
                ru=(
                    "Принимающая компания подает письмо-приглашение через визовый сервис Astana "
                    "Hub "
                    "и портал vmp.gov.kz с приложением паспорта и трудового договора."
                ),
                kz=(
                    "Қабылдаушы компания Astana Hub визалық сервисі және vmp.gov.kz порталы "
                    "арқылы паспорт көшірмесі мен еңбек шартын қоса шақыру хатын жолдайды."
                ),
            ),
            deadlines_sla=TrilingualText(
                en=(
                    "Migration Police visa-invitation approval takes 5 working days; foreign "
                    "employees and hosts must register arrival via eQonaq within 3 working days of "
                    "entry."
                ),
                ru=(
                    "Согласование визового приглашения в миграционной службе занимает 5 рабочих "
                    "дней; уведомление о прибытии иностранца через eQonaq подается в течение 3 "
                    "рабочих дней."
                ),
                kz=(
                    "Көші-қон қызметінде визалық шақыруды келісу 5 жұмыс күнін алады; шетелдіктің "
                    "келгені туралы eQonaq хабарламасы 3 жұмыс күні ішінде берілуі тиіс."
                ),
            ),
            guarantees_terms=TrilingualText(
                en=(
                    "C3 visas for Astana Hub participants can be issued and renewed inside "
                    "Kazakhstan for up to 5 years and extend accompanying family C3 visas to "
                    "spouses and children."
                ),
                ru=(
                    "Виза C3 для участников Astana Hub выдается и продлевается на территории РК "
                    "сроком до 5 лет с правом оформления сопровождающих виз C3 для супругов и "
                    "детей."
                ),
                kz=(
                    "Astana Hub қатысушыларына C3 визасы ҚР аумағында 5 жылға дейін беріліп, "
                    "ұзартылады және жұбайы мен балаларына ілеспе C3 визасын алуға мүмкіндік "
                    "береді."
                ),
            ),
            obligations_limits=TrilingualText(
                en=(
                    "Foreign founders entering Kazakhstan on visa-free or tourist regimes cannot "
                    "register a new Kazakhstan LLP without first obtaining a C5 business-immigrant "
                    "visa (unless EAEU)."
                ),
                ru=(
                    "Иностранные граждане (кроме стран ЕАЭС) не вправе регистрировать новое ТОО "
                    "по безвизовому или туристическому въезду без получения визы бизнес-иммигранта "
                    "C5."
                ),
                kz=(
                    "ЕАЭО елдерінен басқа шетелдік азаматтар визасыз немесе туристік режимде "
                    "C5 бизнес-иммигрант визасын алмай жаңа ЖШС тіркей алмайды."
                ),
            ),
            exceptions_special=TrilingualText(
                en=(
                    "Investor visa category A5 applies to qualifying foreign investors committing "
                    "capital under Kazakhstan's investment framework, granting multi-year entry "
                    "and residency paths."
                ),
                ru=(
                    "Инвестиционная виза категории A5 выдается иностранным инвесторам при "
                    "подтверждении инвестиций в экономику РК с возможностью последующего ВНЖ."
                ),
                kz=(
                    "A5 санатындағы инвестициялық виза ҚР экономикасына инвестиция салатын "
                    "шетелдік инвесторларға беріліп, кейін ықтиярхат алуға жол ашады."
                ),
            ),
            disputes_compliance=TrilingualText(
                en=(
                    "Failure to file eQonaq arrival notifications within 3 working days or "
                    "overstaying visa validity exposes both host company and employee to "
                    "administrative sanctions."
                ),
                ru=(
                    "Несвоевременная подача уведомления eQonaq (свыше 3 рабочих дней) или "
                    "просрочка визы влечет административные штрафы для компании и сотрудника."
                ),
                kz=(
                    "eQonaq хабарламасын 3 жұмыс күнінен кешіктіру немесе виза мерзімін өткізіп "
                    "алу компанияға да, қызметкерге де әкімшілік айыппұл салуға әкеледі."
                ),
            ),
        ),
        TopicSpec(
            slug="ah05_reporting_obligations",
            doc_id="astana_hub_guides_2025",
            source_type="astana_hub",
            article_ref="AH-GUIDE-005",
            effective_date="2025-03-01",
            topic_name=TrilingualText(
                en="Quarterly & Annual Participant Activity Reporting Obligations",
                ru="Ежеквартальная и годовая отчетность участников Astana Hub",
                kz="Astana Hub қатысушыларының тоқсандық және жылдық есептілігі",
            ),
            core_norm=TrilingualText(
                en=(
                    "Every Astana Hub participant must submit mandatory quarterly operational "
                    "reports covering ICT revenue, IT service exports, headcount, and investment "
                    "raised."
                ),
                ru=(
                    "Каждый участник Astana Hub обязан сдавать ежеквартальный отчет о выручке "
                    "от ИКТ, экспорте ИТ-услуг, численности персонала и привлеченных инвестициях."
                ),
                kz=(
                    "Әрбір Astana Hub қатысушысы АКТ табысы, IT-қызметтер экспорты, қызметкерлер "
                    "саны және тартылған инвестициялар туралы тоқсандық есеп тапсыруға міндетті."
                ),
            ),
            eligibility=TrilingualText(
                en=(
                    "Applies to 100 percent of active resident and extraterritorial participants, "
                    "including early-stage pre-revenue startups submitting zero-revenue "
                    "declarations."
                ),
                ru=(
                    "Обязательно для 100 процентов резидентов и экстерриториальных участников, "
                    "включая стартапы на ранней стадии с нулевой выручкой (нулевой отчет)."
                ),
                kz=(
                    "Барлық резидент және экстерриториалды қатысушыларға, соның ішінде табысы "
                    "нөлдік бастапқы кезеңдегі стартаптарға (нөлдік есеп) міндетті."
                ),
            ),
            documents_channel=TrilingualText(
                en=(
                    "Filed digitally through the Astana Hub Participant Personal Cabinet "
                    "(astanahub.com) signed via company EDS along with quarterly revenue summary "
                    "schedules."
                ),
                ru=(
                    "Сдается в электронном виде через Личный кабинет участника на astanahub.com "
                    "с подписанием ЭЦП компании и приложением реестра доходов."
                ),
                kz=(
                    "astanahub.com сайтындағы Қатысушының жеке кабинеті арқылы компания ЭЦҚ-мен "
                    "қол қойылып, кірістер тізілімімен бірге электрондық түрде тапсырылады."
                ),
            ),
            deadlines_sla=TrilingualText(
                en=(
                    "Quarterly reports are due no later than the 25th calendar day of the month "
                    "following the reporting quarter (April 25, July 25, October 25, and January "
                    "25)."
                ),
                ru=(
                    "Квартальный отчет подается не позднее 25-го числа месяца, следующего за "
                    "отчетным кварталом (25 апреля, 25 июля, 25 октября и 25 января)."
                ),
                kz=(
                    "Тоқсандық есеп есепті тоқсаннан кейінгі айдың 25-күнінен кешіктірмей "
                    "(25 сәуір, 25 шілде, 25 қазан және 25 қаңтар) тапсырылуы тиіс."
                ),
            ),
            guarantees_terms=TrilingualText(
                en=(
                    "Aggregated participant reporting is anonymized for national ICT ecosystem "
                    "statistics while keeping individual company commercial contracts confidential."
                ),
                ru=(
                    "Агрегированные данные отчетов обезличиваются для статистики ИТ-отрасли при "
                    "сохранении коммерческой конфиденциальности договоров отдельных компаний."
                ),
                kz=(
                    "Есептердің жиынтық деректері жеке компаниялардың коммерциялық құпиясын "
                    "сақтай отырып, ұлттық IT-экожүйе статистикасы үшін иесіздендіріледі."
                ),
            ),
            obligations_limits=TrilingualText(
                en=(
                    "Participants must also settle the 1 percent quarterly service fee on reported "
                    "revenue within the payment window specified in the invoice issued after "
                    "filing."
                ),
                ru=(
                    "Участник обязан оплачивать квартальный сбор 1 процент от подтвержденной "
                    "выручки в сроки, указанные в счете после принятия отчета."
                ),
                kz=(
                    "Қатысушы есеп қабылданғаннан кейін ұсынылған шоттағы мерзімде расталған "
                    "кірістің 1 пайызы мөлшеріндегі тоқсандық алымды төлеуге міндетті."
                ),
            ),
            exceptions_special=TrilingualText(
                en=(
                    "Annual audited financial statements or reconciliations may be requested "
                    "during targeted Hub compliance monitoring of high-revenue participants."
                ),
                ru=(
                    "При плановом мониторинге крупных участников технопарк вправе запросить "
                    "годовую финансовую сверку и первичные ИТ-контракты."
                ),
                kz=(
                    "Ірі қатысушыларды жоспарлы мониторингтеу кезінде технопарк жылдық қаржылық "
                    "салыстыру мен бастапқы IT-шарттарды сұрата алады."
                ),
            ),
            disputes_compliance=TrilingualText(
                en=(
                    "Failing to submit quarterly reports twice consecutively or concealing "
                    "non-priority revenue constitutes formal grounds for participant certificate "
                    "revocation."
                ),
                ru=(
                    "Несдача квартальной отчетности дважды подряд либо сокрытие непрофильных "
                    "доходов является основанием для лишения статуса участника Astana Hub."
                ),
                kz=(
                    "Тоқсандық есепті қатарынан екі рет тапсырмау немесе бейіндік емес кірісті "
                    "жасыру Astana Hub қатысушысы мәртебесінен айыруға негіз болады."
                ),
            ),
        ),
        TopicSpec(
            slug="ah06_foreign_hiring",
            doc_id="astana_hub_guides_2025",
            source_type="astana_hub",
            article_ref="AH-GUIDE-006",
            effective_date="2025-03-01",
            topic_name=TrilingualText(
                en="Foreign IT Specialist Hiring & Work-Permit Quota Exemption",
                ru="Найм иностранных ИТ-специалистов без квот и разрешений на работу",
                kz="Шетелдік IT-мамандарды квотасыз және рұқсатсыз жалдау",
            ),
            core_norm=TrilingualText(
                en=(
                    "Astana Hub participants are exempt from standard Kazakhstan foreign labor "
                    "quotas and local work-permit fees when hiring foreign IT specialists and "
                    "executives."
                ),
                ru=(
                    "Участники Astana Hub освобождены от получения стандартных разрешений на "
                    "привлечение иностранной рабочей силы (ИРС) и квотирования при найме ИТ-кадров."
                ),
                kz=(
                    "Astana Hub қатысушылары шетелдік IT-мамандар мен басшыларды жалдау кезінде "
                    "шетелдік жұмыс күшін тартуға рұқсат алудан және квотадан босатылған."
                ),
            ),
            eligibility=TrilingualText(
                en=(
                    "Applies to foreign software engineers, data scientists, architects, product "
                    "managers, and C-level managers employed directly by an active Hub participant."
                ),
                ru=(
                    "Распространяется на иностранных разработчиков, data scientists, архитекторов, "
                    "продакт-менеджеров и топ-менеджеров в штате действующего участника."
                ),
                kz=(
                    "Қолданыстағы қатысушының штатындағы шетелдік бағдарламашыларға, data "
                    "scientist мамандарға, сәулетшілерге және топ-менеджерлерге қолданылады."
                ),
            ),
            documents_channel=TrilingualText(
                en=(
                    "Employer executes a Kazakhstan Labor Code contract, registers it in ESUТD "
                    "(enbek.kz), uploads employee records to the Hub portal, and files migration "
                    "registration."
                ),
                ru=(
                    "Работодатель заключает трудовой договор по ТК РК, регистрирует его в ЕСУТД "
                    "(enbek.kz), вносит данные в кабинет Astana Hub и подает уведомление в "
                    "миграцию."
                ),
                kz=(
                    "Жұмыс беруші ҚР ЕК бойынша еңбек шартын жасап, оны ЕШБЖ-да (enbek.kz) "
                    "тіркейді, Astana Hub кабинетіне енгізеді және көші-қонға хабарлайды."
                ),
            ),
            deadlines_sla=TrilingualText(
                en=(
                    "Astana Hub foreign-staff registration letter is issued within 3-5 working "
                    "days, enabling fast C3 visa issuance without the 30-60 day standard "
                    "labor-permit queue."
                ),
                ru=(
                    "Подтверждение Astana Hub выдается за 3–5 рабочих дней, позволяя оформить "
                    "визу C3 без стандартной 30–60-дневной процедуры квотирования ИРС."
                ),
                kz=(
                    "Astana Hub растауы 3–5 жұмыс күнінде беріліп, стандартты 30–60 күндік "
                    "шетелдік жұмыс күші квотасынсыз C3 визасын жылдам алуға мүмкіндік береді."
                ),
            ),
            guarantees_terms=TrilingualText(
                en=(
                    "Foreign employees of participants must receive Kazakhstan IINs, local bank "
                    "salary transfers, and full Labor Code protections matching citizen employees."
                ),
                ru=(
                    "Иностранные сотрудники участников оформляют ИИН РК, получают зарплату на "
                    "счет в тенге и пользуются полными гарантиями Трудового кодекса РК."
                ),
                kz=(
                    "Қатысушылардың шетелдік қызметкерлері ҚР ЖСН алып, жалақысын теңгемен "
                    "банк шотына алады және ҚР Еңбек кодексінің толық кепілдіктерін пайдаланады."
                ),
            ),
            obligations_limits=TrilingualText(
                en=(
                    "Participants cannot second or outstaff visa-sponsored foreign specialists "
                    "to non-participant companies; employment must serve the participant's own ICT "
                    "project."
                ),
                ru=(
                    "Участникам запрещено передавать привлеченных иностранцев по аутстаффингу "
                    "сторонним компаниям вне Astana Hub; специалист должен работать в проекте "
                    "участника."
                ),
                kz=(
                    "Қатысушыларға тартылған шетелдік мамандарды Astana Hub-тан тыс компанияларға "
                    "аутстаффингке беруге тыйым салынады; маман қатысушының өз жобасында істеуі "
                    "тиіс."
                ),
            ),
            exceptions_special=TrilingualText(
                en=(
                    "Citizens of EAEU member states (Armenia, Belarus, Kyrgyzstan, Russia) already "
                    "work in Kazakhstan without visas via temporary residence permits (РВП)."
                ),
                ru=(
                    "Граждане стран ЕАЭС (Армения, Беларусь, Кыргызстан, Россия) трудоустраиваются "
                    "в РК без визы на основании разрешения на временное проживание (РВП)."
                ),
                kz=(
                    "ЕАЭО елдерінің (Армения, Беларусь, Қырғызстан, Ресей) азаматтары ҚР-да "
                    "визасыз уақытша тұруға рұқсат (УТР) негізінде жұмысқа орналасады."
                ),
            ),
            disputes_compliance=TrilingualText(
                en=(
                    "Upon termination of a foreign specialist's contract, the host participant "
                    "must notify Astana Hub and migration authorities within 3 working days."
                ),
                ru=(
                    "При расторжении трудового договора с иностранным специалистом участник "
                    "обязан уведомить Astana Hub и миграционную службу в течение 3 рабочих дней."
                ),
                kz=(
                    "Шетелдік маманмен еңбек шарты бұзылғанда қатысушы 3 жұмыс күні ішінде "
                    "Astana Hub пен көші-қон қызметін хабардар етуге міндетті."
                ),
            ),
        ),
        TopicSpec(
            slug="ah07_certificate_revocation",
            doc_id="astana_hub_guides_2025",
            source_type="astana_hub",
            article_ref="AH-GUIDE-007",
            effective_date="2025-03-01",
            topic_name=TrilingualText(
                en="Participant Certificate Amendment, Renewal & Revocation Rules",
                ru="Изменение, продление и аннулирование Свидетельства участника Astana Hub",
                kz="Astana Hub қатысушысы куәлігін өзгерту, ұзарту және күшін жою",
            ),
            core_norm=TrilingualText(
                en=(
                    "Astana Hub monitors participant compliance continuously and may suspend or "
                    "revoke a Participant Certificate for material breaches of the Conditions "
                    "Agreement."
                ),
                ru=(
                    "Astana Hub проводит постоянный мониторинг соблюдения условий и вправе "
                    "приостановить или аннулировать Свидетельство участника при существенных "
                    "нарушениях."
                ),
                kz=(
                    "Astana Hub талаптардың орындалуын тұрақты бақылайды және келісімшартты "
                    "елеулі түрде бұзған жағдайда Қатысушы куәлігін тоқтата немесе жоя алады."
                ),
            ),
            eligibility=TrilingualText(
                en=(
                    "Participants wishing to add a new priority ICT activity code or pivot their "
                    "product must submit an amendment request before invoicing under the new scope."
                ),
                ru=(
                    "При расширении перечня приоритетных ИКТ-услуг или пивоте продукта участник "
                    "обязан заранее согласовать изменение бизнес-плана до выставления счетов."
                ),
                kz=(
                    "Басым АКТ қызметтерін кеңейткенде немесе өнім бағытын өзгерткенде қатысушы "
                    "шот ұсынбай тұрып бизнес-жоспар өзгерісін алдын ала келісуі тиіс."
                ),
            ),
            documents_channel=TrilingualText(
                en=(
                    "Amendment, voluntary exit, or company-name update notifications are filed "
                    "via the Participant Personal Cabinet on astanahub.com with supporting "
                    "corporate resolutions."
                ),
                ru=(
                    "Заявки на обновление данных, добавление ИКТ-видов или добровольный выход "
                    "подаются через Личный кабинет на astanahub.com с приложением решений "
                    "участников."
                ),
                kz=(
                    "Деректерді жаңарту, АКТ түрлерін қосу немесе ерікті шығу өтінімдері "
                    "astanahub.com жеке кабинеті арқылы құрылтайшылар шешімімен бірге беріледі."
                ),
            ),
            deadlines_sla=TrilingualText(
                en=(
                    "For curable administrative infractions (such as overdue reports or 1% fee "
                    "arrears), Astana Hub issues a written notice granting up to 30 calendar days "
                    "to cure."
                ),
                ru=(
                    "При устранимых нарушениях (просрочка отчета или сбора 1%) Astana Hub "
                    "направляет уведомление со сроком устранения до 30 календарных дней."
                ),
                kz=(
                    "Түзетілетін әкімшілік бұзушылықтарда (есеп не 1% алымды кешіктіру) Astana Hub "
                    "30 күнтізбелік күнге дейін түзету мерзімі бар жазбаша ескерту жолдайды."
                ),
            ),
            guarantees_terms=TrilingualText(
                en=(
                    "Voluntary withdrawal from Astana Hub is permitted at any time after settling "
                    "outstanding quarterly reports and 1 percent service fees."
                ),
                ru=(
                    "Добровольный выход из числа участников допускается в любое время после "
                    "сдачи финальной отчетности и погашения начисленного сбора 1%."
                ),
                kz=(
                    "Соңғы есептілікті тапсырып, есептелген 1% алымды өтегеннен кейін кез келген "
                    "уақытта қатысушылар қатарынан ерікті түрде шығуға рұқсат етіледі."
                ),
            ),
            obligations_limits=TrilingualText(
                en=(
                    "Core revocation grounds include earning non-priority income, submitting "
                    "falsified declarations, failing to file 2 consecutive quarterly reports, or "
                    "bankruptcy."
                ),
                ru=(
                    "Основания аннулирования: получение непрофильного дохода, недостоверные "
                    "сведения, пропуск 2 квартальных отчетов подряд или ликвидация/банкротство."
                ),
                kz=(
                    "Куәлікті жою негіздері: бейіндік емес табыс алу, жалған дерек беру, "
                    "қатарынан 2 тоқсандық есепті тапсырмау немесе таратылу/банкроттық."
                ),
            ),
            exceptions_special=TrilingualText(
                en=(
                    "Corporate restructuring (e.g., shareholder entry during VC fundraising) does "
                    "not revoke status provided the LLP BIN remains intact and Hub is notified "
                    "within 10 working days."
                ),
                ru=(
                    "Изменение состава участников (привлечение венчурного инвестора) не прекращает "
                    "статус при сохранении БИН компании и уведомлении Hub в течение 10 рабочих "
                    "дней."
                ),
                kz=(
                    "Венчурлық инвестор тарту кезінде құрылтайшылар құрамының өзгеруі БСН "
                    "сақталса және 10 жұмыс күнінде Hub хабардар етілсе, мәртебені жоймайды."
                ),
            ),
            disputes_compliance=TrilingualText(
                en=(
                    "Decisions to revoke participant status may be appealed in writing to the "
                    "Astana Hub Appeal Commission or challenged under Kazakhstan administrative "
                    "procedure."
                ),
                ru=(
                    "Решение об аннулировании статуса может быть обжаловано в апелляционной "
                    "комиссии Astana Hub либо в судебном порядке по АППК РК."
                ),
                kz=(
                    "Мәртебені жою туралы шешімге Astana Hub апелляциялық комиссиясында немесе "
                    "ҚР ӘРПК бойынша сот тәртібімен шағымдануға болады."
                ),
            ),
        ),
        TopicSpec(
            slug="ah08_ip_licensing",
            doc_id="astana_hub_guides_2025",
            source_type="astana_hub",
            article_ref="AH-GUIDE-008",
            effective_date="2025-03-01",
            topic_name=TrilingualText(
                en="Software Intellectual Property Ownership & Licensing Compliance",
                ru="Интеллектуальная собственность на ПО и лицензионный комплаенс",
                kz="Бағдарламалық қамтылымның зияткерлік меншігі және лицензиялау",
            ),
            core_norm=TrilingualText(
                en=(
                    "Astana Hub startups must maintain clean IP chain-of-title proving that "
                    "proprietary code, models, and designs belong to the Kazakhstan legal entity."
                ),
                ru=(
                    "Стартапы Astana Hub должны обеспечивать чистую цепочку прав ИС, подтверждая "
                    "принадлежность исходного кода, моделей и дизайна казахстанскому юрлицу."
                ),
                kz=(
                    "Astana Hub стартаптары бастапқы кодтың, модельдер мен дизайнның қазақстандық "
                    "заңды тұлғаға тиесілі екенін дәлелдейтін таза ЗМ құқықтар тізбегін сақтауы "
                    "тиіс."
                ),
            ),
            eligibility=TrilingualText(
                en=(
                    "Critical for SaaS vendors, AI product startups, and B2B software exporters "
                    "undergoing Expert Commission review or institutional VC due diligence."
                ),
                ru=(
                    "Критично для SaaS-компаний, ИИ-стартапов и экспортеров ПО при проверке "
                    "Экспертной комиссии и due diligence венчурных фондов."
                ),
                kz=(
                    "SaaS-компаниялар, ЖИ-стартаптар және БҚ экспорттаушылар үшін Сараптама "
                    "комиссиясы мен венчурлық қорлардың due diligence тексеруінде өте маңызды."
                ),
            ),
            documents_channel=TrilingualText(
                en=(
                    "Best practices include written work-for-hire IP assignment clauses in labor "
                    "contracts, contractor IP transfer acts, and optional copyright deposit at "
                    "Qazpatent (kazpatent.kz)."
                ),
                ru=(
                    "Включает пункты о служебных произведениях в трудовых договорах, акты "
                    "передачи прав от подрядчиков и депонирование авторских прав в Qazpatent "
                    "(kazpatent.kz)."
                ),
                kz=(
                    "Еңбек шарттарындағы қызметтік туынды тармақтарын, мердігерлерден құқық "
                    "беру актілерін және Qazpatent-те (kazpatent.kz) авторлық құқықты тіркеуді "
                    "қамтиды."
                ),
            ),
            deadlines_sla=TrilingualText(
                en=(
                    "Online copyright certificate registration for software code through Qazpatent "
                    "takes 1 working day after filing via EDS."
                ),
                ru=(
                    "Электронная регистрация авторского права на программу для ЭВМ в Qazpatent "
                    "занимает 1 рабочий день с момента подачи заявки с ЭЦП."
                ),
                kz=(
                    "Qazpatent-те ЭЕМ бағдарламасына авторлық құқықты электрондық тіркеу ЭЦҚ-мен "
                    "өтінім бергеннен кейін 1 жұмыс күнін алады."
                ),
            ),
            guarantees_terms=TrilingualText(
                en=(
                    "Under Kazakhstan Copyright Law, software code is protected as a literary "
                    "work automatically upon creation; Qazpatent registration provides "
                    "date-stamped evidentiary proof."
                ),
                ru=(
                    "По закону РК об авторском праве программный код охраняется с момента "
                    "создания; "
                    "свидетельство Qazpatent служит официальным доказательством даты приоритета."
                ),
                kz=(
                    "ҚР авторлық құқық туралы заңы бойынша бағдарламалық код жасалған сәттен "
                    "қорғалады; Qazpatent куәлігі басымдық күнінің ресми дәлелі болады."
                ),
            ),
            obligations_limits=TrilingualText(
                en=(
                    "Startups shipping proprietary SaaS must audit third-party open-source "
                    "dependencies to avoid unintentional copyleft (GPL/AGPL) license contamination."
                ),
                ru=(
                    "Коммерческие SaaS-стартапы обязаны проводить аудит open-source библиотек "
                    "для исключения рисков вирусных копилефт-лицензий (GPL/AGPL)."
                ),
                kz=(
                    "Коммерциялық SaaS-стартаптар GPL/AGPL сияқты копилефт-лицензия тәуекелдерін "
                    "болдырмау үшін open-source кітапханаларына аудит жүргізуі тиіс."
                ),
            ),
            exceptions_special=TrilingualText(
                en=(
                    "Software developed for foreign affiliates under intercompany R&D contracts "
                    "must clearly separate Kazakhstan-owned background IP from assigned "
                    "deliverables."
                ),
                ru=(
                    "При разработке ПО для зарубежных аффилированных структур договоры НИОКР "
                    "должны четко разграничивать фоновую ИС и передаваемые результаты."
                ),
                kz=(
                    "Шетелдік үлестес компанияларға БҚ әзірлеуде ҒЗТКЖ шарттары фондық ЗМ мен "
                    "берілетін нәтижелерді нақты ажыратуы тиіс."
                ),
            ),
            disputes_compliance=TrilingualText(
                en=(
                    "Unassigned founder or contractor code is the most frequent blocker in "
                    "Seed/Series A "
                    "closing; retroactive confirmatory IP assignment deeds resolve legacy gaps."
                ),
                ru=(
                    "Неоформленная передача кода от фаундеров или фрилансеров — частый блокер "
                    "инвестиционных раундов, устраняемый договором отчуждения исключительных прав."
                ),
                kz=(
                    "Негізін қалаушылар не фрилансерлерден код құқығын ресімдемеу инвестициялық "
                    "раундтардағы басты кедергі болып табылады және айрықша құқық беру шартымен "
                    "шешіледі."
                ),
            ),
        ),
        TopicSpec(
            slug="ah09_it_export",
            doc_id="astana_hub_guides_2025",
            source_type="astana_hub",
            article_ref="AH-GUIDE-009",
            effective_date="2025-03-01",
            topic_name=TrilingualText(
                en="Cross-Border IT Service Export & Currency Control Basics",
                ru="Экспорт ИТ-услуг и основы валютного контроля для участников",
                kz="IT-қызметтер экспорты және валюталық бақылау негіздері",
            ),
            core_norm=TrilingualText(
                en=(
                    "Astana Hub actively supports cross-border export of SaaS subscriptions, "
                    "custom software engineering, and AI consulting with simplified digital "
                    "documentation."
                ),
                ru=(
                    "Astana Hub поддерживает экспорт SaaS-подписок, заказной разработки ПО и "
                    "ИИ-консалтинга за рубеж с соблюдением правил валютного контроля РК."
                ),
                kz=(
                    "Astana Hub ҚР валюталық бақылау талаптарын сақтай отырып, SaaS-жазылымдарды, "
                    "тапсырыстық БҚ әзірлеуді және ЖИ-консалтингті шетелге экспорттауды қолдайды."
                ),
            ),
            eligibility=TrilingualText(
                en=(
                    "Applies to any Kazakhstan Hub participant invoicing foreign B2B clients or "
                    "global B2C app stores (Apple App Store, Google Play, Stripe-enabled "
                    "resellers)."
                ),
                ru=(
                    "Применяется ко всем участникам, выставляющим счета зарубежным B2B-клиентам "
                    "или получающим выплаты от App Store, Google Play и международных платформ."
                ),
                kz=(
                    "Шетелдік B2B-клиенттерге шот ұсынатын немесе App Store, Google Play және "
                    "халықаралық платформалардан төлем алатын барлық қатысушыларға қолданылады."
                ),
            ),
            documents_channel=TrilingualText(
                en=(
                    "Requires bilingual export contract (or public SaaS Terms of Service offer), "
                    "commercial invoices matching SWIFT incoming wires, and signed acceptance acts."
                ),
                ru=(
                    "Требуются двуязычный экспортный контракт (или публичная оферта SaaS), "
                    "инвойсы под входящие SWIFT-переводы и подписанные акты выполненных работ."
                ),
                kz=(
                    "Екі тілдегі экспорттық келісімшарт (немесе жария SaaS офертасы), кіріс "
                    "SWIFT аударымдарына сәйкес инвойстар және орындалған жұмыс актілері қажет."
                ),
            ),
            deadlines_sla=TrilingualText(
                en=(
                    "Export contracts exceeding the USD 50,000 equivalent threshold require "
                    "obtaining an Account Registration Number (УНК) from the servicing Kazakhstan "
                    "bank."
                ),
                ru=(
                    "Экспортные контракты на сумму свыше эквивалента 50 000 долларов США "
                    "подлежат присвоению учетного номера контракта (УНК) в обслуживающем банке РК."
                ),
                kz=(
                    "Сомасы 50 000 АҚШ доллары баламасынан асатын экспорттық келісімшарттарға "
                    "қызмет көрсететін ҚР банкінде келісімшарттың есептік нөмірі (КЕН) беріледі."
                ),
            ),
            guarantees_terms=TrilingualText(
                en=(
                    "Export proceeds received in USD, EUR, or GBP can be retained in corporate "
                    "foreign-currency bank accounts in Kazakhstan without mandatory conversion."
                ),
                ru=(
                    "Валютная выручка в USD, EUR или GBP может храниться на валютных счетах "
                    "компании в банках РК без требования обязательной продажи валюты."
                ),
                kz=(
                    "USD, EUR немесе GBP валютасындағы экспорттық түсімді міндетті айырбастаусыз "
                    "ҚР банктеріндегі компанияның валюталық шоттарында сақтауға болады."
                ),
            ),
            obligations_limits=TrilingualText(
                en=(
                    "Exporters must repatriate foreign-currency earnings to Kazakhstan bank "
                    "accounts within the repatriation deadline agreed in the export contract."
                ),
                ru=(
                    "Экспортеры обязаны обеспечить репатриацию валютной выручки на счета в "
                    "банках РК в сроки, установленные внешнеэкономическим контрактом."
                ),
                kz=(
                    "Экспорттаушылар валюталық түсімді сыртқы экономикалық шартта белгіленген "
                    "мерзімде ҚР банктеріндегі шоттарға репатриациялауды қамтамасыз етуі тиіс."
                ),
            ),
            exceptions_special=TrilingualText(
                en=(
                    "For contracts below USD 50,000 equivalent, banks perform simplified currency "
                    "monitoring using standard invoices and payment purpose codes without УНК."
                ),
                ru=(
                    "По контрактам до эквивалента 50 000 USD банки проводят упрощенный валютный "
                    "контроль по инвойсу и коду назначения платежа (КНП) без оформления УНК."
                ),
                kz=(
                    "50 000 АҚШ долларына дейінгі шарттар бойынша банктер КЕН ресімдемей-ақ "
                    "инвойс және төлем мақсаты коды (ТМК) арқылы жеңілдетілген бақылау жүргізеді."
                ),
            ),
            disputes_compliance=TrilingualText(
                en=(
                    "Late currency repatriation beyond contractual terms without a signed "
                    "addendum triggers National Bank monitoring notifications and potential fines."
                ),
                ru=(
                    "Просрочка репатриации валюты без подписанного дополнительного соглашения о "
                    "продлении сроков оплаты влечет уведомление Нацбанка и штрафы."
                ),
                kz=(
                    "Төлем мерзімін ұзарту туралы қосымша келісімсіз валютаны репатриациялауды "
                    "кешіктіру Ұлттық Банк хабарламасы мен айыппұлдарға әкеледі."
                ),
            ),
        ),
        TopicSpec(
            slug="ah10_acceleration_programs",
            doc_id="astana_hub_guides_2025",
            source_type="astana_hub",
            article_ref="AH-GUIDE-010",
            effective_date="2025-03-01",
            topic_name=TrilingualText(
                en="Astana Hub Acceleration, Incubation & Seed Money Programs",
                ru="Акселерация, инкубация и грантовые программы Seed Money в Astana Hub",
                kz="Astana Hub акселерация, инкубация және Seed Money бағдарламалары",
            ),
            core_norm=TrilingualText(
                en=(
                    "Astana Hub operates zero-equity startup growth programs including Startup "
                    "Garage (incubation), Scalerator (export acceleration), AI'preneurs, and Seed "
                    "Money financing."
                ),
                ru=(
                    "Astana Hub реализует программы развития стартапов без входа в капитал: "
                    "Startup Garage, Scalerator, AI'preneurs, Hero Training и финансирование Seed "
                    "Money."
                ),
                kz=(
                    "Astana Hub үлеске кірмейтін стартаптарды дамыту бағдарламаларын жүргізеді: "
                    "Startup Garage, Scalerator, AI'preneurs, Hero Training және Seed Money "
                    "қаржыландыруы."
                ),
            ),
            eligibility=TrilingualText(
                en=(
                    "Open to early-stage founders (MVP stage for Startup Garage) through "
                    "revenue-generating startups (traction stage for Scalerator and international "
                    "tracks)."
                ),
                ru=(
                    "Открыты для команд от стадии идеи/MVP (Startup Garage) до стартапов с "
                    "первой выручкой и экспортным потенциалом (Scalerator и зарубежные треки)."
                ),
                kz=(
                    "Идея/MVP кезеңіндегі командалардан (Startup Garage) бастап алғашқы табысы "
                    "мен экспорттық әлеуеті бар стартаптарға (Scalerator) дейін ашық."
                ),
            ),
            documents_channel=TrilingualText(
                en=(
                    "Applications open in seasonal cohorts on astanahub.com requiring a pitch "
                    "deck, product demo link, traction metrics, and founder interview."
                ),
                ru=(
                    "Набор идет потоками на astanahub.com; требуются питч-дек, ссылка на демо "
                    "продукта, метрики трекшена и прохождение экспертного интервью."
                ),
                kz=(
                    "Қабылдау astanahub.com сайтында ағындар бойынша өтеді; питч-дек, өнім "
                    "демосына сілтеме, трекшен метрикалары және сараптамалық сұхбат қажет."
                ),
            ),
            deadlines_sla=TrilingualText(
                en=(
                    "Incubation and acceleration cohorts run 8 to 12 weeks with weekly tracker "
                    "sessions, customer-development sprints, and a concluding Demo Day for "
                    "investors."
                ),
                ru=(
                    "Потоки инкубации и акселерации длятся 8–12 недель с еженедельным трекингом, "
                    "гипотезами CustDev и финальным Demo Day перед венчурными инвесторами."
                ),
                kz=(
                    "Инкубация және акселерация ағындары апта сайынғы трекингпен, CustDev "
                    "спринттерімен және венчурлық инвесторлар алдындағы Demo Day-мен 8–12 аптаға "
                    "созылады."
                ),
            ),
            guarantees_terms=TrilingualText(
                en=(
                    "Core acceleration cohorts are free and zero-equity; selected startups access "
                    "partner cloud credits (AWS/Google Cloud/Azure) and Seed Money up to 20 "
                    "million KZT."
                ),
                ru=(
                    "Базовые программы бесплатны и не требуют доли в компании; финалисты получают "
                    "облачные кредиты партнеров и доступ к Seed Money до 20 млн тенге."
                ),
                kz=(
                    "Негізгі бағдарламалар тегін және компания үлесін талап етпейді; финалистер "
                    "серіктестік бұлтты кредиттерге және 20 млн теңгеге дейінгі Seed Money-ге қол "
                    "жеткізеді."
                ),
            ),
            obligations_limits=TrilingualText(
                en=(
                    "Seed Money recipients must achieve contractual product and revenue KPIs "
                    "and submit targeted expense-use reports with verified vendor invoices."
                ),
                ru=(
                    "Получатели финансирования Seed Money обязаны выполнить договорные KPI по "
                    "продукту и выручке и подтвердить целевое расходование средств первичными "
                    "документами."
                ),
                kz=(
                    "Seed Money қаржыландыруын алушылар өнім мен табыс бойынша шарттық KPI "
                    "орындауға және қаражаттың мақсатты жұмсалуын құжаттармен растауға міндетті."
                ),
            ),
            exceptions_special=TrilingualText(
                en=(
                    "Silicon Valley Hero Training and Silkway Accelerator cohorts include "
                    "cross-border founders from Central Asia, Caucasus, and Mongolia partnering "
                    "with Hub."
                ),
                ru=(
                    "Программы Hero Training (Кремниевая долина) и Silkway Accelerator открыты "
                    "также для стартапов Центральной Азии, Кавказа и Монголии."
                ),
                kz=(
                    "Hero Training (Кремний алқабы) және Silkway Accelerator бағдарламалары "
                    "Орталық Азия, Кавказ және Моңғолия стартаптары үшін де ашық."
                ),
            ),
            disputes_compliance=TrilingualText(
                en=(
                    "Non-targeted spending of Seed Money funds or abandonment of program "
                    "milestones requires pro-rata return of unused or non-compliant disbursements."
                ),
                ru=(
                    "Нецелевое использование средств Seed Money или невыполнение обязательств "
                    "влечет требование возврата финансирования согласно условиям договора."
                ),
                kz=(
                    "Seed Money қаражатын мақсатсыз пайдалану немесе міндеттемелерді орындамау "
                    "шарт талаптарына сай қаражатты қайтаруды талап етеді."
                ),
            ),
        ),
        TopicSpec(
            slug="ah11_campus_coworking",
            doc_id="astana_hub_guides_2025",
            source_type="astana_hub",
            article_ref="AH-GUIDE-011",
            effective_date="2025-03-01",
            topic_name=TrilingualText(
                en="Resident Coworking, Office Lease & Campus Infrastructure",
                ru="Коворкинг, аренда офисов и инфраструктура кампуса Astana Hub",
                kz="Astana Hub кампусының коворкингі, кеңсе жалдауы және инфрақұрылымы",
            ),
            core_norm=TrilingualText(
                en=(
                    "Astana Hub operates physical innovation campus pavilions on the Astana "
                    "EXPO grounds offering preferential office leases, coworking desks, and event "
                    "halls."
                ),
                ru=(
                    "Astana Hub предоставляет резидентам физическую инфраструктуру на территории "
                    "ЭКСПО в Астане: льготную аренду офисов, коворкинг-места и ивент-холлы."
                ),
                kz=(
                    "Astana Hub резиденттерге Астанадағы ЭКСПО аумағында физикалық инфрақұрылым "
                    "ұсынады: жеңілдетілген кеңсе жалдау, коворкинг орындары және ивент-холлдар."
                ),
            ),
            eligibility=TrilingualText(
                en=(
                    "Office lease allocations prioritize registered Astana Hub participants, "
                    "tech-education schools, corporate R&D labs, and accredited venture funds."
                ),
                ru=(
                    "Приоритет при распределении офисов имеют зарегистрированные участники "
                    "Astana Hub, ИТ-школы, корпоративные R&D-лаборатории и венчурные фонды."
                ),
                kz=(
                    "Кеңсе орындарын бөлуде тіркелген Astana Hub қатысушылары, IT-мектептер, "
                    "корпоративтік R&D-зертханалар мен венчурлық қорлар басымдыққа ие."
                ),
            ),
            documents_channel=TrilingualText(
                en=(
                    "Space applications are filed through the Astana Hub campus portal specifying "
                    "team headcount, desired square footage, and expected tenancy term."
                ),
                ru=(
                    "Заявка на аренду офиса или коворкинга подается в личном кабинете на "
                    "портале с указанием численности команды, площади и срока аренды."
                ),
                kz=(
                    "Кеңсе немесе коворкинг жалдау өтінімі порталдағы жеке кабинетте команда "
                    "саны, ауданы және жалдау мерзімі көрсетіліп беріледі."
                ),
            ),
            deadlines_sla=TrilingualText(
                en=(
                    "Coworking access passes are activated within 2 working days of agreement "
                    "signing; private office allocations follow quarterly availability reviews."
                ),
                ru=(
                    "Пропуска в коворкинг активируются в течение 2 рабочих дней после подписания "
                    "договора; выделение отдельных офисов зависит от квартального наличия площадей."
                ),
                kz=(
                    "Коворкингке кіру рұқсатнамалары шартқа қол қойылғаннан кейін 2 жұмыс күнінде "
                    "белсендіріледі; жеке кеңселер бос орындарға қарай тоқсан сайын бөлінеді."
                ),
            ),
            guarantees_terms=TrilingualText(
                en=(
                    "Residents benefit from 24/7 campus security, high-speed fiber internet, "
                    "bookable meeting rooms, and free tech-community meetup venues."
                ),
                ru=(
                    "Резидентам доступны круглосуточная охрана 24/7, высокоскоростной интернет, "
                    "переговорные комнаты и бесплатные площадки для ИТ-митапов."
                ),
                kz=(
                    "Резиденттерге тәулік бойғы 24/7 күзет, жоғары жылдамдықты интернет, "
                    "келіссөз бөлмелері және IT-митаптарға арналған тегін алаңдар қолжетімді."
                ),
            ),
            obligations_limits=TrilingualText(
                en=(
                    "Subleasing allocated Hub offices to third parties or using campus premises "
                    "for non-ICT commercial activities is strictly forbidden."
                ),
                ru=(
                    "Субаренда выделенных офисов третьим лицам и использование помещений "
                    "технопарка "
                    "для непрофильной не-ИТ деятельности строго запрещены."
                ),
                kz=(
                    "Бөлінген кеңселерді үшінші тұлғаларға қосалқы жалға беру және технопарк "
                    "үй-жайларын бейіндік емес қызметке пайдалану қатаң тыйым салынған."
                ),
            ),
            exceptions_special=TrilingualText(
                en=(
                    "Regional IT hubs partnered with Astana Hub across Kazakhstan's oblasts "
                    "provide satellite coworking and startup events outside Astana."
                ),
                ru=(
                    "Сеть региональных ИТ-хабов — партнеров Astana Hub в областях Казахстана "
                    "обеспечивает коворкинг и мероприятия для стартапов за пределами Астаны."
                ),
                kz=(
                    "Қазақстан облыстарындағы Astana Hub серіктес өңірлік IT-хабтар желісі "
                    "Астанадан тыс жерлерде стартаптарға коворкинг пен іс-шаралар ұсынады."
                ),
            ),
            disputes_compliance=TrilingualText(
                en=(
                    "Repeated lease arrears or revocation of Astana Hub participant status "
                    "triggers standard 30-day office lease termination notice."
                ),
                ru=(
                    "Систематическая просрочка аренды или утрата статуса участника Astana Hub "
                    "влечет расторжение договора аренды офиса с уведомлением за 30 дней."
                ),
                kz=(
                    "Жалдау ақысын жүйелі кешіктіру немесе Astana Hub қатысушысы мәртебесінен "
                    "айырылу 30 күн бұрын ескертумен кеңсе жалдау шартын бұзуға әкеледі."
                ),
            ),
        ),
        TopicSpec(
            slug="ah12_data_protection",
            doc_id="astana_hub_guides_2025",
            source_type="astana_hub",
            article_ref="AH-GUIDE-012",
            effective_date="2025-03-01",
            topic_name=TrilingualText(
                en="Personal Data Localization & Cybersecurity Baseline for Startups",
                ru="Защита персональных данных, локализация и кибербезопасность стартапов",
                kz="Стартаптар үшін дербес деректерді қорғау, локализация және киберқауіпсіздік",
            ),
            core_norm=TrilingualText(
                en=(
                    "Under the Kazakhstan Law on Personal Data and Their Protection, startups "
                    "collecting personal data of Kazakhstan citizens must store primary databases "
                    "on servers physically located within the territory of the Republic of "
                    "Kazakhstan."
                ),
                ru=(
                    "По закону РК 'О персональных данных и их защите' стартапы, собирающие "
                    "персональные данные граждан РК, обязаны хранить базы данных на серверах на "
                    "территории РК."
                ),
                kz=(
                    "ҚР 'Дербес деректер және оларды қорғау туралы' заңы бойынша ҚР азаматтарының "
                    "дербес деректерін жинайтын стартаптар базаларды ҚР аумағындағы серверлерде "
                    "сақтауы тиіс."
                ),
            ),
            eligibility=TrilingualText(
                en=(
                    "Applies to all Kazakhstan IT companies, SaaS platforms, mobile apps, and "
                    "AI services processing identifiable personal data (IIN, phone, email, "
                    "biometrics)."
                ),
                ru=(
                    "Распространяется на все ИТ-компании, SaaS-платформы, мобильные приложения "
                    "и ИИ-сервисы РК, обрабатывающие персональные данные (ИИН, телефон, биометрия)."
                ),
                kz=(
                    "Дербес деректерді (ЖСН, телефон, email, биометрия) өңдейтін барлық ҚР "
                    "IT-компанияларына, SaaS-платформаларға, мобильді қосымшалар мен "
                    "ЖИ-сервистерге қолданылады."
                ),
            ),
            documents_channel=TrilingualText(
                en=(
                    "Startups must publish a Privacy Policy, collect verifiable user consent "
                    "(including eGov Digital Consent Control / КДП integration where applicable), "
                    "and designate an internal Data Protection Officer."
                ),
                ru=(
                    "Стартап обязан опубликовать политику конфиденциальности, собирать "
                    "подтвержденное согласие субъектов (включая интеграцию с сервисом КДП) и "
                    "назначить ответственного за ПДн."
                ),
                kz=(
                    "Стартап құпиялылық саясатын жариялауға, пайдаланушының расталған келісімін "
                    "(қажет болса ДҚБ сервисімен) жинауға және дербес деректерге жауапты тұлғаны "
                    "тағайындауға міндетті."
                ),
            ),
            deadlines_sla=TrilingualText(
                en=(
                    "Confirmed personal-data security breaches must be reported to the authorized "
                    "body (Information Security Committee of MDDIAI / КИБ МЦРИАП) within 1 working "
                    "day of detection."
                ),
                ru=(
                    "О выявленном инциденте утечки персональных данных владелец базы обязан "
                    "уведомить Комитет по информационной безопасности (КИБ МЦРИАП) в течение 1 "
                    "рабочего дня."
                ),
                kz=(
                    "Дербес деректердің таралу инциденті анықталған сәттен бастап 1 жұмыс күні "
                    "ішінде Ақпараттық қауіпсіздік комитетіне (ЦДИАӨМ АҚК) хабарлау міндетті."
                ),
            ),
            guarantees_terms=TrilingualText(
                en=(
                    "Data subjects have statutory rights to request access, correction, "
                    "blocking, or withdrawal of consent for processing their personal data."
                ),
                ru=(
                    "Субъекты персональных данных имеют законное право запрашивать доступ, "
                    "исправление, блокирование или отзыв согласия на обработку своих данных."
                ),
                kz=(
                    "Дербес деректер субъектілері өз деректеріне қол жеткізуді, түзетуді, "
                    "бұғаттауды немесе өңдеуге келісімді кері қайтаруды талап етуге құқылы."
                ),
            ),
            obligations_limits=TrilingualText(
                en=(
                    "Collecting excessive personal data unrelated to declared service purposes "
                    "(such as storing unnecessary copies of ID cards) is prohibited by law."
                ),
                ru=(
                    "Сбор избыточных персональных данных, не связанных с заявленной целью "
                    "(включая незаконное хранение копий удостоверений личности), запрещен законом."
                ),
                kz=(
                    "Мәлімделген мақсатқа қатысы жоқ артық дербес деректерді жинау (соның "
                    "ішінде жеке куәлік көшірмелерін заңсыз сақтау) заңмен тыйым салынған."
                ),
            ),
            exceptions_special=TrilingualText(
                en=(
                    "Cross-border transfer of personal data is allowed only to jurisdictions "
                    "ensuring adequate data protection or with explicit written/electronic consent "
                    "of the data subject."
                ),
                ru=(
                    "Трансграничная передача данных допускается в страны с адекватным уровнем "
                    "защиты либо при наличии отдельного прямого согласия субъекта данных."
                ),
                kz=(
                    "Дербес деректерді трансшекаралық беру тиісті қорғау деңгейі бар елдерге "
                    "немесе субъектінің жеке тікелей келісімімен ғана рұқсат етіледі."
                ),
            ),
            disputes_compliance=TrilingualText(
                en=(
                    "Violations of data localization, missing consent logs, or unreported "
                    "breaches incur administrative fines under Article 79 of the Code of "
                    "Administrative Offenses."
                ),
                ru=(
                    "Нарушение требований локализации, отсутствие согласия или сокрытие утечки "
                    "влекут административные штрафы по статье 79 КоАП РК."
                ),
                kz=(
                    "Локализация талаптарын бұзу, келісімнің болмауы немесе дерек таралуын "
                    "жасыру ҚР ӘҚБтК 79-бабы бойынша әкімшілік айыппұлдарға әкеп соғады."
                ),
            ),
        ),
    ]


def build_all_chunks() -> list[dict[str, str]]:
    """Build all 1,080 deterministic trilingual corpus chunks."""
    topics = _labor_code_topics() + _egov_service_topics() + _astana_hub_topics()
    chunks: list[dict[str, str]] = []
    languages: tuple[Language, ...] = ("en", "ru", "kz")

    domain_prefix = {
        "labor_code": {
            "en": "Kazakhstan Labor Code",
            "ru": "Трудовой кодекс РК",
            "kz": "ҚР Еңбек кодексі",
        },
        "egov_service": {
            "en": "eGov.kz Public Service Guide",
            "ru": "Регламент госуслуги eGov.kz",
            "kz": "eGov.kz мемлекеттік қызмет нұсқаулығы",
        },
        "astana_hub": {
            "en": "Astana Hub Legal & Startup Guide",
            "ru": "Правовое руководство Astana Hub",
            "kz": "Astana Hub құқықтық нұсқаулығы",
        },
    }

    for topic in topics:
        for facet_key, section_sym, facet_label in FACETS:
            facet_body: TrilingualText = getattr(topic, facet_key)
            for lang in languages:
                chunk_id = f"{topic.source_type}__{topic.slug}__{facet_key}__{lang}"
                article_ref = f"{topic.article_ref} {section_sym}"
                title = f"{topic.topic_name.get(lang)} — {facet_label.get(lang)}"
                prefix = domain_prefix[topic.source_type][lang]
                text = (
                    f"[{prefix} | {article_ref}] {topic.topic_name.get(lang)} "
                    f"({facet_label.get(lang)}): {facet_body.get(lang)}"
                )
                canonical = f"{chunk_id}|{article_ref}|{title}|{text}|{topic.effective_date}"
                digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
                chunks.append(
                    {
                        "chunk_id": chunk_id,
                        "doc_id": topic.doc_id,
                        "source_type": topic.source_type,
                        "language": lang,
                        "article_ref": article_ref,
                        "title": title,
                        "text": text,
                        "effective_date": topic.effective_date,
                        "sha256": digest,
                    }
                )
    return chunks


def write_corpus(output_path: Path) -> int:
    """Write deterministic JSONL corpus to output_path and return chunk count."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    chunks = build_all_chunks()
    with output_path.open("w", encoding="utf-8") as fh:
        for chunk in chunks:
            fh.write(json.dumps(chunk, ensure_ascii=False) + "\n")
    return len(chunks)


def main() -> None:
    out = Path("data/corpus/kz_public_docs.jsonl")
    count = write_corpus(out)
    print(f"Wrote {count} deterministic trilingual chunks to {out}")


if __name__ == "__main__":
    main()
