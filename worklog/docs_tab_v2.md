# Docs tab, second version: plan

**Goal:** the owner reads our documents gladly, finds the next thing to do, and works through the concerns one by one.
**State 2026-12-29:** step 0 and steps 1 to 6 built. Plan reviewed by Fable before steps 1 to 6; what changed: reading mode came first, ids become links from an index (most were plain text), the state line of a concern is the one that counts, search hits name which of equal headings they mean, sections fold.
**Not taken from the review:** narrower text (the owner asked for more width); tables under the outline (they would cover it; reading mode and *Enlarge* do the job).
**Open:** "Run this check" button into Run Control; formulas (13 pages in `docs/design_study/`); overview pictures for 01 and 02 and the three small legend tables of DESIGN; not tried on the A6000.
**Rules:** the `.md` files stay the only source and read well on GitHub and in Copilot; plain modules, offline, no new library; no HTML of a document runs.

## Build, in this order
| # | What | Reader's gain | From the Markdown | Size |
|---|---|---|---|---|
| 1 | **Pictures and summaries in the main pages** (text only, below) | understands a page in 30 seconds | new mermaid blocks and a short "In short" section | M |
| 2 | **Concern board**: each concern shows a state chip (open, confirmed, cleared, fixed); a row of filters with counts at the top; closed ones fold | sees what is left, works one by one | a line `- **Status:** open` in each concern; the chips come from that line on any page | M |
| 3 | **Peek**: resting on a link to another section (F-41, DC-1, FP-10) shows that section in a small card | follows a reference without losing the place | the existing links; the page is fetched on rest, last 20 kept | M |
| 4 | **Tables that work**: sort by a click on the header, a filter field from 12 rows on | finds the row in long registers | every table; the order of the file is the default | S |
| 5 | **Search that lands**: `/` focuses it, arrows and Enter work, the hit opens at its section with the words marked | no second search inside the page | the existing search, plus the heading's anchor | S |
| 6 | **Reading mode**: one button hides both side lists, remembered | the whole monitor for wide tables and diagrams | none | S |

## Content (step 1)
- `CONCERNS.md`: a flow recording -> labels -> loader -> training -> evaluation, with the concern numbers at the place where each one bites.
- `GT_ROUTE.md`: the route as a flowchart with its gates.
- `gt_full_power/DESIGN.md`: today's model beside the target model; what is new is marked.
- `dataset_checks/README.md`: one check from the form to the report to the decision.
- Start page: three questions ("What do I check next?", "How does the model work?", "What do I build next?") above the list of documents.

## Not now
- Writing the state from the workbench: the tab is read-only, and two places for one state drift apart. The report goes into the page with the commit.
- "Run this check" button: needs a stable link into a form of Run Control. Good next step after 1 to 6.
- Formulas (KaTeX, about 1 MB with fonts): few pages need them. Charts from tables, reading progress, export: no decision gets better.

## Done when
Each step has a test in `tests/frontend/test_docs.js`; the six main pages were looked at at 1920 and 2560 px, dark and light; all diagrams draw.
