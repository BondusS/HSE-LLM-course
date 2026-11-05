# Ручная проверка

Одинаковые 8 тестовых примеров для base, full FT и baseline LoRA.
Качественный разбор пишется в README после просмотра этих ответов.

## 1. row 0

**Вопрос**

Which organizations were founded in 1972, but became WOSM members until 1977?

**Схема**

```
CREATE TABLE table_104858_1 (name_of_member_organization VARCHAR, year_member_organization_was_founded VARCHAR, year_current_scouting_organization_joined_wosm VARCHAR)
```

**Эталон**

```
SELECT name_of_member_organization FROM table_104858_1 WHERE year_member_organization_was_founded = "1972" AND year_current_scouting_organization_joined_wosm = "1977"
```

**base**

```
SELECT name_of_member_organization FROM table_104858_1 WHERE year_member_organization_was_founded = '1972' AND year_current_scouting_organization_joined_wosm <= '1977'
```

**full_ft**

```
SELECT name_of_member_organization FROM table_104858_1 WHERE year_member_organization_was_founded = "1972" AND year_current_scouting_organization_joined_wosm < 1977
```

**lora_baseline**

```
SELECT name_of_member_organization FROM table_104858_1 WHERE year_member_organization_was_founded = "1972" AND year_current_scouting_organization_joined_wosm < 1977
```

## 2. row 1

**Вопрос**

What opponent has april 10 as the date?

**Схема**

```
CREATE TABLE table_name_14 (opponent VARCHAR, date VARCHAR)
```

**Эталон**

```
SELECT opponent FROM table_name_14 WHERE date = "april 10"
```

**base**

```
SELECT opponent FROM table_name_14 WHERE date = 'april 10'
```

**full_ft**

```
SELECT opponent FROM table_name_14 WHERE date = "april 10"
```

**lora_baseline**

```
SELECT opponent FROM table_name_14 WHERE date = "april 10"
```

## 3. row 2

**Вопрос**

How many audition city's are there with an episode air date of June 24, 2010?

**Схема**

```
CREATE TABLE table_27615445_1 (audition_city VARCHAR, episode_air_date VARCHAR)
```

**Эталон**

```
SELECT COUNT(audition_city) FROM table_27615445_1 WHERE episode_air_date = "June 24, 2010"
```

**base**

```
SELECT COUNT(audition_city) FROM table_27615445_1 WHERE episode_air_date = 'June 24, 2010'
```

**full_ft**

```
SELECT COUNT(audition_city) FROM table_27615445_1 WHERE episode_air_date = "June 24, 2010"
```

**lora_baseline**

```
SELECT COUNT(audition_city) FROM table_27615445_1 WHERE episode_air_date = "June 24, 2010"
```

## 4. row 3

**Вопрос**

What was the highest pick for Penn State?

**Схема**

```
CREATE TABLE table_name_57 (pick__number INTEGER, college VARCHAR)
```

**Эталон**

```
SELECT MAX(pick__number) FROM table_name_57 WHERE college = "penn state"
```

**base**

```
SELECT MAX(pick__number) FROM table_name_57 WHERE college = 'Penn State'
```

**full_ft**

```
SELECT MAX(pick__number) FROM table_name_57 WHERE college = "penn state"
```

**lora_baseline**

```
SELECT MAX(pick__number) FROM table_name_57 WHERE college = "penn state"
```

## 5. row 4

**Вопрос**

How many clubs remained when there were 4 winners from the previous round?

**Схема**

```
CREATE TABLE table_29566686_1 (clubs_remaining VARCHAR, winners_from_previous_round VARCHAR)
```

**Эталон**

```
SELECT clubs_remaining FROM table_29566686_1 WHERE winners_from_previous_round = 4
```

**base**

```
SELECT COUNT(clubs_remaining) FROM table_29566686_1 WHERE winners_from_previous_round = '4'
```

**full_ft**

```
SELECT clubs_remaining FROM table_29566686_1 WHERE winners_from_previous_round = "4"
```

**lora_baseline**

```
SELECT COUNT(clubs_remaining) FROM table_29566686_1 WHERE winners_from_previous_round = "4"
```

## 6. row 5

**Вопрос**

What is the lowest Not Outs with an average lower than 31.25, fewer than 13 matches, and fewer than 327 runs?

**Схема**

```
CREATE TABLE table_name_8 (not_outs INTEGER, runs VARCHAR, average VARCHAR, matches VARCHAR)
```

**Эталон**

```
SELECT MIN(not_outs) FROM table_name_8 WHERE average < 31.25 AND matches < 13 AND runs < 327
```

**base**

```
SELECT MIN(not_outs) FROM table_name_8 WHERE average < 31.25 AND matches < 13 AND runs < 327
```

**full_ft**

```
SELECT MIN(not_outs) FROM table_name_8 WHERE average < 31.25 AND matches < 13 AND runs < 327
```

**lora_baseline**

```
SELECT MIN(not_outs) FROM table_name_8 WHERE average < 31.25 AND matches < 13 AND runs < 327
```

## 7. row 6

**Вопрос**

What is the Street Address of the Building with 17 Floors?

**Схема**

```
CREATE TABLE table_name_70 (street_address VARCHAR, floors VARCHAR)
```

**Эталон**

```
SELECT street_address FROM table_name_70 WHERE floors = 17
```

**base**

```
SELECT street_address FROM table_name_70 WHERE floors = '17'
```

**full_ft**

```
SELECT street_address FROM table_name_70 WHERE floors = "17"
```

**lora_baseline**

```
SELECT street_address FROM table_name_70 WHERE floors = "17"
```

## 8. row 7

**Вопрос**

Who was eliminated by being pinned after a spear at  22:50?

**Схема**

```
CREATE TABLE table_29692554_2 (wrestler VARCHAR, method_of_elimination VARCHAR, time VARCHAR)
```

**Эталон**

```
SELECT wrestler FROM table_29692554_2 WHERE method_of_elimination = "Pinned after a spear" AND time = "22:50"
```

**base**

```
SELECT wrestler FROM table_29692554_2 WHERE method_of_elimination = "pinned" AND time = "22:50" AND REPLACE(method_of_elimination, "after", "") = "spear";
```

**full_ft**

```
SELECT wrestler FROM table_29692554_2 WHERE method_of_elimination = "Pinned after a spear" AND time = "22:50"
```

**lora_baseline**

```
SELECT wrestler FROM table_29692554_2 WHERE method_of_elimination = "Pinned after a spear" AND time = "22:50"
```
