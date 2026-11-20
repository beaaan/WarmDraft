# Data card: banking77

- Source: [PolyAI/banking77](https://huggingface.co/datasets/PolyAI/banking77) at revision `1846984189f2`
- Language: en · classes: activate_my_card, age_limit, apple_pay_or_google_pay, atm_support, automatic_top_up, balance_not_updated_after_bank_transfer, balance_not_updated_after_cheque_or_cash_deposit, beneficiary_not_allowed, cancel_transfer, card_about_to_expire, card_acceptance, card_arrival, card_delivery_estimate, card_linking, card_not_working, card_payment_fee_charged, card_payment_not_recognised, card_payment_wrong_exchange_rate, card_swallowed, cash_withdrawal_charge, cash_withdrawal_not_recognised, change_pin, compromised_card, contactless_not_working, country_support, declined_card_payment, declined_cash_withdrawal, declined_transfer, direct_debit_payment_not_recognised, disposable_card_limits, edit_personal_details, exchange_charge, exchange_rate, exchange_via_app, extra_charge_on_statement, failed_transfer, fiat_currency_support, get_disposable_virtual_card, get_physical_card, getting_spare_card, getting_virtual_card, lost_or_stolen_card, lost_or_stolen_phone, order_physical_card, passcode_forgotten, pending_card_payment, pending_cash_withdrawal, pending_top_up, pending_transfer, pin_blocked, receiving_money, Refund_not_showing_up, request_refund, reverted_card_payment?, supported_cards_and_currencies, terminate_account, top_up_by_bank_transfer_charge, top_up_by_card_charge, top_up_by_cash_or_cheque, top_up_failed, top_up_limits, top_up_reverted, topping_up_by_card, transaction_charged_twice, transfer_fee_charged, transfer_into_account, transfer_not_received_by_recipient, transfer_timing, unable_to_verify_identity, verify_my_identity, verify_source_of_funds, verify_top_up, virtual_card_not_working, visa_or_mastercard, why_verify_identity, wrong_amount_of_cash_received, wrong_exchange_rate_for_cash_withdrawal · role: eval
- Vocabulary: 2000 uni/bigrams (min df 2) fitted on 10003 unlabelled train texts

## Size, balance, length, coverage

| split   |     n |   empty/whitespace texts |   tokens mean |   tokens median |   tokens p95 |   % n-grams in vocab |   % texts with no vocab hit |
|:--------|------:|-------------------------:|--------------:|----------------:|-------------:|---------------------:|----------------------------:|
| train   | 10003 |                        0 |         12.25 |              10 |           30 |                80.73 |                           0 |
| test    |  3080 |                        0 |         11.22 |               9 |           25 |                80.62 |                           0 |

| class                                            |   train |   train % |   test |   test % |
|:-------------------------------------------------|--------:|----------:|-------:|---------:|
| activate_my_card                                 |     159 |      1.59 |     40 |      1.3 |
| age_limit                                        |     110 |      1.1  |     40 |      1.3 |
| apple_pay_or_google_pay                          |     126 |      1.26 |     40 |      1.3 |
| atm_support                                      |      87 |      0.87 |     40 |      1.3 |
| automatic_top_up                                 |     127 |      1.27 |     40 |      1.3 |
| balance_not_updated_after_bank_transfer          |     171 |      1.71 |     40 |      1.3 |
| balance_not_updated_after_cheque_or_cash_deposit |     181 |      1.81 |     40 |      1.3 |
| beneficiary_not_allowed                          |     156 |      1.56 |     40 |      1.3 |
| cancel_transfer                                  |     157 |      1.57 |     40 |      1.3 |
| card_about_to_expire                             |     129 |      1.29 |     40 |      1.3 |
| card_acceptance                                  |      59 |      0.59 |     40 |      1.3 |
| card_arrival                                     |     153 |      1.53 |     40 |      1.3 |
| card_delivery_estimate                           |     112 |      1.12 |     40 |      1.3 |
| card_linking                                     |     139 |      1.39 |     40 |      1.3 |
| card_not_working                                 |     112 |      1.12 |     40 |      1.3 |
| card_payment_fee_charged                         |     187 |      1.87 |     40 |      1.3 |
| card_payment_not_recognised                      |     168 |      1.68 |     40 |      1.3 |
| card_payment_wrong_exchange_rate                 |     167 |      1.67 |     40 |      1.3 |
| card_swallowed                                   |      61 |      0.61 |     40 |      1.3 |
| cash_withdrawal_charge                           |     177 |      1.77 |     40 |      1.3 |
| cash_withdrawal_not_recognised                   |     160 |      1.6  |     40 |      1.3 |
| change_pin                                       |     122 |      1.22 |     40 |      1.3 |
| compromised_card                                 |      86 |      0.86 |     40 |      1.3 |
| contactless_not_working                          |      35 |      0.35 |     40 |      1.3 |
| country_support                                  |     129 |      1.29 |     40 |      1.3 |
| declined_card_payment                            |     153 |      1.53 |     40 |      1.3 |
| declined_cash_withdrawal                         |     173 |      1.73 |     40 |      1.3 |
| declined_transfer                                |     133 |      1.33 |     40 |      1.3 |
| direct_debit_payment_not_recognised              |     182 |      1.82 |     40 |      1.3 |
| disposable_card_limits                           |     121 |      1.21 |     40 |      1.3 |
| edit_personal_details                            |     121 |      1.21 |     40 |      1.3 |
| exchange_charge                                  |     121 |      1.21 |     40 |      1.3 |
| exchange_rate                                    |     112 |      1.12 |     40 |      1.3 |
| exchange_via_app                                 |     118 |      1.18 |     40 |      1.3 |
| extra_charge_on_statement                        |     166 |      1.66 |     40 |      1.3 |
| failed_transfer                                  |     137 |      1.37 |     40 |      1.3 |
| fiat_currency_support                            |     126 |      1.26 |     40 |      1.3 |
| get_disposable_virtual_card                      |      97 |      0.97 |     40 |      1.3 |
| get_physical_card                                |     106 |      1.06 |     40 |      1.3 |
| getting_spare_card                               |     129 |      1.29 |     40 |      1.3 |
| getting_virtual_card                             |      98 |      0.98 |     40 |      1.3 |
| lost_or_stolen_card                              |      82 |      0.82 |     40 |      1.3 |
| lost_or_stolen_phone                             |     121 |      1.21 |     40 |      1.3 |
| order_physical_card                              |     120 |      1.2  |     40 |      1.3 |
| passcode_forgotten                               |     105 |      1.05 |     40 |      1.3 |
| pending_card_payment                             |     159 |      1.59 |     40 |      1.3 |
| pending_cash_withdrawal                          |     143 |      1.43 |     40 |      1.3 |
| pending_top_up                                   |     149 |      1.49 |     40 |      1.3 |
| pending_transfer                                 |     148 |      1.48 |     40 |      1.3 |
| pin_blocked                                      |     115 |      1.15 |     40 |      1.3 |
| receiving_money                                  |      95 |      0.95 |     40 |      1.3 |
| Refund_not_showing_up                            |     162 |      1.62 |     40 |      1.3 |
| request_refund                                   |     169 |      1.69 |     40 |      1.3 |
| reverted_card_payment?                           |     161 |      1.61 |     40 |      1.3 |
| supported_cards_and_currencies                   |     129 |      1.29 |     40 |      1.3 |
| terminate_account                                |     108 |      1.08 |     40 |      1.3 |
| top_up_by_bank_transfer_charge                   |     111 |      1.11 |     40 |      1.3 |
| top_up_by_card_charge                            |     114 |      1.14 |     40 |      1.3 |
| top_up_by_cash_or_cheque                         |     114 |      1.14 |     40 |      1.3 |
| top_up_failed                                    |     145 |      1.45 |     40 |      1.3 |
| top_up_limits                                    |      97 |      0.97 |     40 |      1.3 |
| top_up_reverted                                  |     146 |      1.46 |     40 |      1.3 |
| topping_up_by_card                               |     103 |      1.03 |     40 |      1.3 |
| transaction_charged_twice                        |     175 |      1.75 |     40 |      1.3 |
| transfer_fee_charged                             |     172 |      1.72 |     40 |      1.3 |
| transfer_into_account                            |     113 |      1.13 |     40 |      1.3 |
| transfer_not_received_by_recipient               |     171 |      1.71 |     40 |      1.3 |
| transfer_timing                                  |     128 |      1.28 |     40 |      1.3 |
| unable_to_verify_identity                        |     102 |      1.02 |     40 |      1.3 |
| verify_my_identity                               |     104 |      1.04 |     40 |      1.3 |
| verify_source_of_funds                           |     113 |      1.13 |     40 |      1.3 |
| verify_top_up                                    |     126 |      1.26 |     40 |      1.3 |
| virtual_card_not_working                         |      41 |      0.41 |     40 |      1.3 |
| visa_or_mastercard                               |     135 |      1.35 |     40 |      1.3 |
| why_verify_identity                              |     121 |      1.21 |     40 |      1.3 |
| wrong_amount_of_cash_received                    |     180 |      1.8  |     40 |      1.3 |
| wrong_exchange_rate_for_cash_withdrawal          |     163 |      1.63 |     40 |      1.3 |

## Duplicates and leakage

| check                                                                              |   count |   % of split |
|:-----------------------------------------------------------------------------------|--------:|-------------:|
| exact duplicates within train (rows beyond the first; case and whitespace ignored) |       4 |         0.04 |
| test rows with an exact duplicate in train                                         |       7 |         0.23 |
| test rows identical to a train row once numbers, links and masks are collapsed     |       7 |         0.23 |
| test rows with a near duplicate in train (Jaccard ≥ 0.85, char 5-grams)            |      36 |         1.17 |

Distinct exact-text keys with conflicting labels across the combined train and test rows: 0.
Near matches use MinHash candidates verified by exact Jaccard; candidates can be missed. Cross-split counts are test rows, not pairs. Duplicate rows are retained.
