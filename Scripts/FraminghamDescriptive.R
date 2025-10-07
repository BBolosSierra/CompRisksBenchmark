install.packages("tidyverse")
install.packages("riskCommunicator")

library(tidyverse)
library(riskCommunicator)

data("framingham")

#documentation 
#all coding manuals
#https://biolincc.nhlbi.nih.gov/studies/framcohort/Data_Coding_Manuals/
#coding manual for cohort exams 1-7 "Exams 1-7 (PDF - 94.3 KB)":
#https://biolincc.nhlbi.nih.gov/media/studies/framcohort/Data_Coding_Manuals/Exams%201-7.pdf?link_time=2025-10-04_12:07:00.239925
#https://biolincc.nhlbi.nih.gov/media/studies/framcohort/An_Epidemiological_Investigation_of_Cardiovascular_Disease_(Section_36).pdf?link_time=2025-10-04_12:04:17.168147
#R documentation:
#https://search.r-project.org/CRAN/refmans/riskCommunicator/html/framingham.html

###view the dataset###
print(framingham, width = Inf)
view(framingham)
#Variables of the framingham dataset (Note: Unless otherwise specified, the source of variable coding is the manual.)

#Creating factor variables or decoding variables for demographics

#PID RANDID : RANDOM ID NUMBER TO PRESERVE CONFIDENTIALITY 
 #Unique identification number for each participant. Values range from 2448-999312. (R documentation)
fram_processed <- framingham
fram_processed$RANDID <- as.character(framingham$RANDID)

#AGE 
#Age at exam (years). Values range from 32-81. (R documentation)
#Look at the distribution of age
fram_processed %>% ggplot() + aes(x= AGE) + geom_bar()
min(fram_processed$AGE)
max(fram_processed$AGE)


fram_processed$Agegr <- fram_processed$AGE

for (i in 1:length(fram_processed$Agegr)){
  
  if(fram_processed[i,"AGE"]>= 32 & fram_processed[i,"AGE"] < 45) {
    fram_processed[ i,"Agegr"] <- 1
} else {
  
  if(fram_processed[i,"AGE"]>= 45 & fram_processed[i,"AGE"] < 55){
    fram_processed[i,"Agegr"]  <- 2
} else {
  
  if(fram_processed[i,"AGE"] >= 55 & fram_processed[i,"AGE"] < 65){
    fram_processed[i,"Agegr"] <- 3 
} else{
  
  if(fram_processed[i,"AGE"] >= 65 & fram_processed[i,"AGE"] < 75){
    fram_processed[i,"Agegr"] <- 4
} else{
  
  fram_processed[i,"Agegr"]  <- 5
}
}
}
}
}

fram_processed$Agegr <- factor(fram_processed$Agegr, levels = c("1", "2", "3", "4", "5"),
                               labels = c("Age_gr1","Age_gr2","Age_gr3","Age_gr4","Age_gr5"))

#SEX
 #0001  MAN 
 #0002  WOMAN 
#Creating a factor variable with labels for SEX
fram_processed$SEX <- factor(fram_processed$SEX, levels = c("1", "2"),
                         labels = c("male", "female"))
#educ EDUCATION  (grouped) 
 #1  8TH GRADE OR LESS 
 #2  HIGH SCHOOL, NOT GRADUATE 
 #3  HIGH SCHOOL GRADUATE 
 #4  COLLEGE, NOT GRADUATE 
 #5  COLLEGE GRADUATE 
 #6  POST GRADUATE, BUSINESS COLLEGE, NURSING SCHOOL, MUSIC SCHOOL, ART SCHOOL 
 # 1 + 2 -> 1 8th grade or less, High school, not graduate
 # 3 ->  2 High school graduate
 # 4 -> 3 College, not graduate
 # 5 +6 -> 4 College education

fram_processed$educ <- factor(framingham$educ, levels = c("1", "2", "3", "4"),
                              labels = c ("Elementary", "HS_grad", "College_notgrad", "College_grad"))

#TIME
 #Number of days since baseline exam. Values range from 0-4854. (R documentation)
#PERIOD
 #Examination Cycle. 1 = Period 1, 2 = Period 2, 3 = Period 3. (R documentation)
fram_processed$PERIOD <- factor(framingham$PERIOD, levels =  c("1", "2", "3"),
                             labels = c("P1", "P2", "P3"))

#DEATH 
 #Death from any cause. 0 = Did not occur during followup, 1 = Did occur during followup. (R documentation)
fram_processed$DEATH <- factor(fram_processed$DEATH, levels = c("0", "1"),
                               labels = c("not_occur", "occur"))

#TIMEAP
 #Number of days from Baseline exam to first Angina during the followup or Number of days from Baseline to censor date. 
 #Censor date may be end of followup, death or last known contact date if subject is lost to followup. (R documentation)
#TIMEMI
 #Number of days from Baseline exam to first HOSPMI event during followup or Number of days from Baseline to censor date. 
 #Censor date may be end of followup, death or last known contact date if subject is lost to followup. (R documentation)
#TIMEMIFC
 #Number of days from Baseline exam to first MI_FCHD event during followup or Number of days from Baseline to censor date. 
 #Censor date may be end of followup, death or last known contact date if subject is lost to followup. (R documentation)
#TIMECHD
 #Number of days from Baseline exam to first ANYCHD event during followup or Number of days from Baseline to censor date. 
 #Censor date may be end of followup, death or last known contact date if subject is lost to followup. (R documentation)
#TIMESTRK
 #Number of days from Baseline exam to first STROKE event during followup or Number of days from Baseline to censor date. 
 #Censor date may be end of followup, death or last known contact date if subject is lost to followup. (R documentation)
#TIMECVD
 #Number of days from Baseline exam to first CVD event during followup or Number of days from Baseline to censor date. 
 #Censor date may be end of followup, death or last known contact date if subject is lost to followup. (R documentation)
#TIMEDTH
 #Number of days from Baseline exam to death if occurring during followup or Number of days from Baseline to censor date. 
 #Censor date may be end of followup, or last known contact date if subject is lost to followup. (R documentation)
#TIMEHYP
 #Number of days from Baseline exam to first HYPERTEN event during followup or Number of days from Baseline to censor date. 
 #Censor date may be end of followup, death or last known contact date if subject is lost to followup. (R documentation)



#############################################################################
#Creating factor variables or decoding variables for risk factors

#TOTCHOL: BLOOD ANALYSIS:  SERUM CHOLESTEROL, IN MG/100 ML 
#Serum Total Cholesterol (mg/dL). Values range from 107-696. (R documentation)

#SYSBP Systolic Blood Pressure (mean of last two of three measurements) (mmHg). Values range from 83.5-295. (R documentation)
#PRESSURE:  ADMISSION, SYSTOLIC, EXAM 1 IN MM HG
#BLOOD PRESSURE:  FIRST EXAMINER, SYSTOLIC, EXAM 1 IN MM HG
#BLOOD PRESSURE:  SECOND EXAMINER, SYSTOLIC, EXAM 1 IN MM HG

#DIABP 
#BLOOD PRESSURE:  ADMISSION, DIASTOLIC, EXAM 1 IN MM HG 
#BLOOD PRESSURE:  FIRST EXAMINER, DIASTOLIC, EXAM 1 IN MM HG 
#BLOOD PRESSURE:  SECOND EXAMINER, DIASTOLIC, EXAM 1 IN MM HG

#CURSMOKE
#Current cigarette smoking at exam. 0 = Not current smoker, 1 = Current smoker (R documentation)
fram_processed$CURSMOKE <- factor(fram_processed$CURSMOKE, levels = c("0", "1"),
                             labels = c("Not_smoker", "smoker"))

#CIGPDAY
#Number of cigarettes smoked each day. 0 = Not current smoker. Values range from 0-90 cigarettes per day. (R documentation)

#BMI
#Body Mass Index, weight in kilograms/height meters squared. Values range from 14.43-56.8.(R documentation)

#DIABETES
#Diabetic according to criteria of first exam treated or first exam with casual glucose of 200 mg/dL or more. 
#0 = Not a diabetic, 1 = Diabetic. (R documentation)
fram_processed$DIABETES <- factor(fram_processed$DIABETES, levels = c("0", "1"),
                                  labels = c("Not_diabetic", "diabetic"))

#BPMEDS
#Use of Anti-hypertensive medication at exam. 0 = Not currently used, 1 = Current use. (R documentation)
fram_processed$BPMEDS <- factor(fram_processed$BPMEDS, levels = c("0", "1"),
                                  labels = c("Not_used", "used"))

#HEARTRTE
#Heart rate (Ventricular rate) in beats/min. Values range from 37-220. (R documentation)

#GLUCOSE
#Casual serum glucose (mg/dL). Values range from 39-478. (R documentation)

#HDLC
#High Density Lipoprotein Cholesterol (mg/dL). Available for Period 3 only. Values range from 10-189. (R documentation)

#LDLC
#Low Density Lipoprotein Cholesterol (mg/dL). Available for Period 3 only. Values range from 20-565. (R documentation)

#PREVCHD
#Prevalent Coronary Heart Disease defined as pre-existing Angina Pectoris, Myocardial Infarction (hospitalized, silent or unrecognized), or Coronary Insufficiency (unstable angina). 
#0 = Free of disease, 1 = Prevalent disease. (R documentation)
fram_processed$PREVCHD <- factor(fram_processed$PREVCHD, levels = c("0", "1"),
                             labels = c("Free of disease", "disease"))
#PREVAP
#Prevalent Angina Pectoris at exam. 0 = Free of disease, 1 = Prevalent disease.(R documentation)
fram_processed$PREVAP <- factor(fram_processed$PREVAP, levels = c("0", "1"),
                             labels = c("Free of disease", "disease"))

#PREVMI
#Prevalent Myocardial Infarction. 0 = Free of disease, 1 = Prevalent disease. (R documentation)
fram_processed$PREVMI <- factor(fram_processed$PREVMI, levels = c("0", "1"),
                            labels = c("Free of disease", "disease"))

#PREVSTRK
#Prevalent Stroke. 0 = Free of disease, 1 = Prevalent disease.(R documentation)
fram_processed$PREVSTRK <- factor(fram_processed$PREVSTRK, levels = c("0", "1"),
                            labels = c("Free of disease", "disease"))

#PREVHYP
#Prevalent Hypertensive. Subject was defined as hypertensive if treated or if second exam at which mean systolic was >=140 mmHg or mean Diastolic >=90 mmHg.
#0 = Free of disease, 1 = Prevalent disease. (R documentation)
fram_processed$PREVHYP <- factor(fram_processed$PREVHYP, levels = c("0", "1"),
                              labels = c("Free of disease", "disease"))



#########################################################
#Creating factor variables for events
#Heart disease
#ANGINA 
#Angina Pectoris. 0 = Did not occur during followup, 1 = Did occur during followup. (R documentation)
fram_processed$ANGINA <- factor(fram_processed$ANGINA, levels = c("0", "1"),
                             labels = c("not_occurred", "event"))

#HOSPMI 
#Hospitalized Myocardial Infarction. 0 = Did not occur during followup, 1 = Did occur during followup. (R documentation)
fram_processed$HOSPMI <- factor(fram_processed$HOSPMI, levels = c("0", "1"),
                            labels = c("not_occurred", "event"))

#MI_FCHD
#Hospitalized Myocardial Infarction or Fatal Coronary Heart Disease.
#0 = Did not occur during followup, 1 = Did occur during followup. (R documentation)
fram_processed$MI_FCHD <- factor(fram_processed$MI_FCHD, levels = c("0", "1"),
                            labels = c("not_occurred", "event"))

#ANYCHD
#Angina Pectoris, Myocardial infarction (Hospitalized and silent or unrecognized), Coronary Insufficiency (Unstable Angina), or Fatal Coronary Heart Disease. 
#0 = Did not occur during followup, 1 = Did occur during followup. (R documentation)
fram_processed$ANYCHD <- factor(fram_processed$ANYCHD, levels = c("0", "1"),
                             labels = c("not_occurred", "event"))


#Stroke
#STROKE 
#Atherothrombotic infarction, Cerebral Embolism, Intracerebral Hemorrhage, or Subarachnoid Hemorrhage or Fatal Cerebrovascular Disease.
#0 = Did not occur during followup, 1 = Did occur during followup. (R documentation)
fram_processed$STROKE <- factor(fram_processed$STROKE, levels = c("0", "1"),
                            labels = c("not_occurred", "event"))

#CVD 
#Myocardial infarction (Hospitalized and silent or unrecognized), Fatal Coronary Heart Disease, Atherothrombotic infarction, 
#Cerebral Embolism, Intracerebral Hemorrhage, or Subarachnoid Hemorrhage or Fatal Cerebrovascular Disease. 
#0 = Did not occur during followup, 1 = Did occur during followup. (R documentation)
fram_processed$CVD <- factor(fram_processed$CVD, levels = c("0", "1"),
                            labels = c("not_occurred", "event"))

#High blood pressure
#HYPERTEN 
#Hypertensive. Defined as the first exam treated for high blood pressure or second exam in which either Systolic is 6 140 mmHg or Diastolic 6 90mmHg. 
#0 = Did not occur during followup, 1 = Did occur during followup. (R documentation)
framingham$HYPERTEN <- factor(framingham$HYPERTEN, levels = c("0", "1"),
                         labels = c("not_occurred", "event"))




################################################################
#Descriptive Statistics
#Systolic Blood Pressure#
ggplot(data= framingham)+ geom_point(mapping = aes(x= TIME, y = SYSBP))

fram_processed %>% 
ggplot() + 
aes(x = SYSBP,
    colour = SEX) +
geom_bar() +
facet_wrap(~PERIOD)

#Diastolic Blood Pressure#
ggplot(data= framingham)+ geom_point(mapping = aes(x= TIME, y = DIABP))+
  facet_wrap(~SEX, nrow =1)

fram_processed %>% 
  ggplot() + 
  aes(x = DIABP,
      colour = SEX) +
  geom_bar() +
  facet_wrap(~PERIOD)


#Heart rate by Prevalent Coronary Heart Disease defined as pre-existing Angina Pectoris,
#Myocardial Infarction (hospitalized, silent or unrecognized), or Coronary Insufficiency
#and PERIOD
fram_processed %>% 
 ggplot() +
  aes(x= HEARTRTE) +
geom_boxplot(width = 0.6, colour = "red") +
facet_wrap(~PREVCHD ~PERIOD) 


#Heart rate by Prevalent Angina Pectoris at exam
#and PERIOD
fram_processed %>% 
  ggplot() +
  aes(x= HEARTRTE) +
  geom_boxplot(width = 0.6, colour = "blue") +
  facet_wrap(~PREVAP ~PERIOD) 

#Casual serum glucose by SEX and PERIOD
fram_processed %>% 
  ggplot() +
  aes(x= GLUCOSE) +
  geom_boxplot(width = 0.6, colour = "blue") +
  facet_wrap(~SEX ~PERIOD) 

#Casual serum glucose by SEX and PERIOD and DIABETES
fram_processed %>% 
  ggplot() +
  aes(x= GLUCOSE) +
  geom_boxplot(width = 0.6, colour = "blue") +
  facet_wrap(~SEX ~PERIOD ~DIABETES) 
