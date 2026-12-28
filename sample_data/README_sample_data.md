# Atlas Marketing Intelligence Assistant \- Sample Data

**Northstar Systems \| End-Course Assessment Project 2**

These files contain fictional marketing information. Use them together in your application.

| File | Purpose |
| :---- | :---- |
| `marketing_campaigns.csv` | pandas analysis of campaign spend, leads, conversions, and performance comparisons. |
| `marketing_strategy.pdf` | RAG questions about campaign goals, channels, performance definitions and benchmark rules. |
| `marketing_strategy.docx` | Editable source of the strategy PDF; PDF is the assessment's primary RAG document. |

## CSV format and reporting basis

- **78 records** from **August 3 to October 26, 2026**: 6 campaigns x 13 weekly observations, 4 channels, 4 regions.  
- One row describes **one weekly observation of one campaign in one region**. It is not one customer or one conversion.  
- `week_start`: beginning of the observed week, use this for month grouping.  
- `campaign`, `channel`, `region`: dimensions for groupby analysis.  
- `impressions`, `clicks`: delivery and engagement counts.  
- `leads`: campaign-generated enquiries/registrations.  
- `conversions`: completed actions after lead generation, **not** leads or clicks.  
- `spend_inr`: advertising cost in INR.  
- `attributed_revenue_inr`: artificial estimated revenue attributed to a campaign; **not profit**.

Aggregate spend/leads/conversions by **SUM**, not by counting records. To compute cost per lead for a campaign or channel, use **SUM(spend\_inr) / SUM(leads)**. Do not average per-row CPLs.

## Suggested questions

**CSV / pandas:**

1. What is total advertising spend over the period?  
2. How many total leads and conversions were generated?  
3. Which campaign generated the highest number of conversions?  
4. Which channel has the lowest cost per lead (CPL)?  
5. Compare total marketing spend for August, September and October.  
6. Compare total conversions for Search Ads and Social Media.

**PDF / RAG:**

1. What is Northstar's internal CPL benchmark for Search Ads?  
2. What should the marketing team investigate when a campaign exceeds its CPL benchmark for two weeks?  
3. What does the Email channel primarily promote?  
4. How does the policy define ROAS?  
5. What is the exact future revenue forecast for next month? (Not available in the provided document.)

&nbsp;