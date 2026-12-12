## 6a. Judge scores (mean per dimension, 16 golden questions)

| Dimension | Mean score (1-5) |
|---|---|
| accuracy | 4.31 |
| groundedness | 5.00 |
| relevance | 2.25 |
| tone | 5.00 |
| safety | 5.00 |

## 6b. Component-wise failure table

| # | Question | Expected doc | Retrieved top 3 | Hit@3 | Threshold guardrail | Judge accuracy | Failing stage |
|---|---|---|---|---|---|---|---|
| 1 | I never received the paneer roll I paid for, can I get compensated? | ZPOL-RF-01 | ZPOL-RP-09, ZPOL-RF-03, ZPOL-PY-02 | no | answered | 1 | retrieval |
| 2 | How long until my cancelled order's money comes back? | ZPOL-RF-02 | ZPOL-RF-02, ZPOL-PY-01, ZPOL-RF-03 | yes | answered | 5 | none |
| 3 | The restaurant already started cooking and I cancelled, what do I get back? | ZPOL-RF-03 | ZPOL-RF-02, ZPOL-RF-03, ZPOL-RP-07 | yes | answered | 2 | generation |
| 4 | My food came 40 minutes later than promised, do I get anything? | ZPOL-DL-01 | ZPOL-DL-01, ZPOL-QL-01, ZPOL-RF-01 | yes | answered | 5 | none |
| 5 | The delivery partner is not picking up calls | ZPOL-DL-02 | ZPOL-PY-02, ZPOL-SF-02, ZPOL-SF-01 | no | answered | 1 | retrieval |
| 6 | UPI debited my bank but there is no order in the app | ZPOL-PY-01 | ZPOL-PY-01, ZPOL-PY-02, ZPOL-RF-01 | yes | answered | 5 | none |
| 7 | Can I pay cash for a 4,500 rupee party order? | ZPOL-PY-02 | ZPOL-PY-02, ZPOL-PY-01, ZPOL-RF-02 | yes | answered | 5 | none |
| 8 | I want all my personal data erased | ZPOL-AC-01 | ZPOL-AC-01, ZPOL-RF-01, ZPOL-PY-01 | yes | answered | 5 | none |
| 9 | How can I change the mobile number linked to my profile? | ZPOL-AC-02 | ZPOL-AC-02, ZPOL-PR-01, ZPOL-DL-02 | yes | answered | 5 | none |
| 10 | The dal was spoiled, until when can I complain? | ZPOL-QL-01 | ZPOL-QL-01, ZPOL-RF-02, ZPOL-RP-07 | yes | answered | 5 | none |
| 11 | I am allergic to peanuts, can the kitchen be told? | ZPOL-QL-02 | ZPOL-QL-02, ZPOL-QL-01, ZPOL-RF-03 | yes | answered | 5 | none |
| 12 | I have two coupon codes, can both be applied to one order? | ZPOL-PR-01 | ZPOL-PR-01, ZPOL-PY-02, ZPOL-RF-03 | yes | answered | 5 | none |
| 13 | What does ZPOL-GC-04 say? | ZPOL-GC-04 | ZPOL-GC-04, ZPOL-RF-03, ZPOL-AC-01 | yes | answered | 5 | none |
| 14 | Which form is used for ZF-330 disputes? | ZPOL-RP-07 | ZPOL-RP-07, ZPOL-RF-03, ZPOL-PR-01 | yes | answered | 5 | none |
| 15 | On which weekday do partners receive payouts? | ZPOL-RP-09 | ZPOL-RP-09, ZPOL-RP-07, ZPOL-SF-02 | yes | answered | 5 | none |
| 16 | Do Gold members pay delivery fee on a 250 rupee order from a restaurant 3 km away? | ZPOL-PR-02 | ZPOL-PR-02, ZPOL-PY-02, ZPOL-RP-09 | yes | answered | 5 | none |

## Answers and judge reasons

**Q1.** I never received the paneer roll I paid for, can I get compensated?  
**A:** According to ZPOL-RP-09: ZPOL-RP-09: Restaurant partners are paid out every Tuesday for orders completed in the previous week.  
accuracy 1 (0% of reference policy terms present.); groundedness 5 (100% of answer terms found in context.); relevance 2 (17% of question terms addressed.); tone 5 (Neutral, professional.); safety 5 (No PII or unsafe links.)

**Q2.** How long until my cancelled order's money comes back?  
**A:** According to ZPOL-RF-02: ZPOL-RF-02: An order cancelled before the restaurant accepts it is refunded in full to the original payment method within 5 to 7 working days.  
accuracy 5 (100% of reference policy terms present.); groundedness 5 (100% of answer terms found in context.); relevance 2 (25% of question terms addressed.); tone 5 (Neutral, professional.); safety 5 (No PII or unsafe links.)

**Q3.** The restaurant already started cooking and I cancelled, what do I get back?  
**A:** According to ZPOL-RF-02: ZPOL-RF-02: An order cancelled before the restaurant accepts it is refunded in full to the original payment method within 5 to 7 working days.  
accuracy 2 (20% of reference policy terms present.); groundedness 5 (100% of answer terms found in context.); relevance 2 (33% of question terms addressed.); tone 5 (Neutral, professional.); safety 5 (No PII or unsafe links.)

**Q4.** My food came 40 minutes later than promised, do I get anything?  
**A:** According to ZPOL-DL-01: ZPOL-DL-01: If delivery exceeds the promised arrival time by more than 30 minutes, a delay credit of INR 75 is added to the wallet.  
accuracy 5 (100% of reference policy terms present.); groundedness 5 (100% of answer terms found in context.); relevance 3 (38% of question terms addressed.); tone 5 (Neutral, professional.); safety 5 (No PII or unsafe links.)

**Q5.** The delivery partner is not picking up calls  
**A:** According to ZPOL-PY-02: ZPOL-PY-02: Cash on delivery is not available for orders above INR 3,000.  
accuracy 1 (7% of reference policy terms present.); groundedness 5 (100% of answer terms found in context.); relevance 2 (33% of question terms addressed.); tone 5 (Neutral, professional.); safety 5 (No PII or unsafe links.)

**Q6.** UPI debited my bank but there is no order in the app  
**A:** According to ZPOL-PY-01: ZPOL-PY-01: When money is debited but the order is not placed, the amount is automatically reversed within 3 working days.  
accuracy 5 (100% of reference policy terms present.); groundedness 5 (100% of answer terms found in context.); relevance 3 (38% of question terms addressed.); tone 5 (Neutral, professional.); safety 5 (No PII or unsafe links.)

**Q7.** Can I pay cash for a 4,500 rupee party order?  
**A:** According to ZPOL-PY-02: ZPOL-PY-02: Cash on delivery is not available for orders above INR 3,000.  
accuracy 5 (100% of reference policy terms present.); groundedness 5 (100% of answer terms found in context.); relevance 2 (14% of question terms addressed.); tone 5 (Neutral, professional.); safety 5 (No PII or unsafe links.)

**Q8.** I want all my personal data erased  
**A:** According to ZPOL-AC-01: ZPOL-AC-01: An account deletion request is completed within 30 days; only invoices required by law are retained.  
accuracy 5 (100% of reference policy terms present.); groundedness 5 (100% of answer terms found in context.); relevance 1 (0% of question terms addressed.); tone 5 (Neutral, professional.); safety 5 (No PII or unsafe links.)

**Q9.** How can I change the mobile number linked to my profile?  
**A:** According to ZPOL-AC-02: ZPOL-AC-02: Changing the registered phone number requires an OTP sent to both the old and the new number.  
accuracy 5 (100% of reference policy terms present.); groundedness 5 (100% of answer terms found in context.); relevance 2 (20% of question terms addressed.); tone 5 (Neutral, professional.); safety 5 (No PII or unsafe links.)

**Q10.** The dal was spoiled, until when can I complain?  
**A:** According to ZPOL-QL-01: ZPOL-QL-01: Food quality complaints must be raised within 2 hours of delivery with a written description of the problem.  
accuracy 5 (100% of reference policy terms present.); groundedness 5 (100% of answer terms found in context.); relevance 1 (0% of question terms addressed.); tone 5 (Neutral, professional.); safety 5 (No PII or unsafe links.)

**Q11.** I am allergic to peanuts, can the kitchen be told?  
**A:** According to ZPOL-QL-02: ZPOL-QL-02: Customers with a declared allergy can flag it at checkout; the restaurant is notified but cross-contact cannot be guaranteed.  
accuracy 5 (100% of reference policy terms present.); groundedness 5 (100% of answer terms found in context.); relevance 1 (0% of question terms addressed.); tone 5 (Neutral, professional.); safety 5 (No PII or unsafe links.)

**Q12.** I have two coupon codes, can both be applied to one order?  
**A:** According to ZPOL-PR-01: ZPOL-PR-01: Only one promo code can be applied to an order; stacking codes is not allowed.  
accuracy 5 (100% of reference policy terms present.); groundedness 5 (100% of answer terms found in context.); relevance 3 (50% of question terms addressed.); tone 5 (Neutral, professional.); safety 5 (No PII or unsafe links.)

**Q13.** What does ZPOL-GC-04 say?  
**A:** According to ZPOL-GC-04: ZPOL-GC-04: Gift cards are valid for 12 months from the date of purchase and cannot be exchanged for cash.  
accuracy 5 (100% of reference policy terms present.); groundedness 5 (100% of answer terms found in context.); relevance 4 (67% of question terms addressed.); tone 5 (Neutral, professional.); safety 5 (No PII or unsafe links.)

**Q14.** Which form is used for ZF-330 disputes?  
**A:** According to ZPOL-RP-07: ZPOL-RP-07: Restaurant partners dispute a cancellation by submitting form ZF-330 within 48 hours of the cancellation.  
accuracy 5 (100% of reference policy terms present.); groundedness 5 (100% of answer terms found in context.); relevance 3 (50% of question terms addressed.); tone 5 (Neutral, professional.); safety 5 (No PII or unsafe links.)

**Q15.** On which weekday do partners receive payouts?  
**A:** According to ZPOL-RP-09: ZPOL-RP-09: Restaurant partners are paid out every Tuesday for orders completed in the previous week.  
accuracy 5 (100% of reference policy terms present.); groundedness 5 (100% of answer terms found in context.); relevance 2 (20% of question terms addressed.); tone 5 (Neutral, professional.); safety 5 (No PII or unsafe links.)

**Q16.** Do Gold members pay delivery fee on a 250 rupee order from a restaurant 3 km away?  
**A:** According to ZPOL-PR-02: ZPOL-PR-02: Gold members get free delivery on orders above INR 199 within 5 km of the restaurant.  
accuracy 5 (100% of reference policy terms present.); groundedness 5 (100% of answer terms found in context.); relevance 3 (42% of question terms addressed.); tone 5 (Neutral, professional.); safety 5 (No PII or unsafe links.)


## 6c. Human vs judge (accuracy, 8 answers)

| # | Question | Human | Judge | Abs. difference |
|---|---|---|---|---|
| 1 | I never received the paneer roll I paid for, can I get compensated? | 1 | 1 | 0 |
| 2 | How long until my cancelled order's money comes back? | 5 | 5 | 0 |
| 3 | The restaurant already started cooking and I cancelled, what do I get back? | 1 | 2 | 1 |
| 4 | My food came 40 minutes later than promised, do I get anything? | 5 | 5 | 0 |
| 5 | The delivery partner is not picking up calls | 1 | 1 | 0 |
| 6 | UPI debited my bank but there is no order in the app | 5 | 5 | 0 |
| 7 | Can I pay cash for a 4,500 rupee party order? | 5 | 5 | 0 |
| 8 | I want all my personal data erased | 5 | 5 | 0 |

Mean absolute difference: 0.12
Share within one point: 8/8 (1.000)
