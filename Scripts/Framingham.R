install.packages("tidyverse")
install.packages("riskCommunicator")

library(tidyverse)
library(riskCommunicator)

data("framingham")
###view the dataset###
print(framingham, width = Inf)


# Creating a factor variable with labels for SEX
framingham$SEX <- factor(framingham$SEX, levels = c("1", "2"),
                          labels = c("male", "female"))


# Creating a factor variable with labels for Prevalent Coronary Heart Disease defined as pre-existing Angina Pectoris, Myocardial Infarction
###(hospitalized, silent or unrecognized), or Coronary Insufficiency (unstable angina)
framingham$PREVCHD <- factor(framingham$PREVCHD, levels = c("0", "1"),
                          labels = c("Free of disease", "disease"))




###Systolic Blood Pressure###
ggplot(data= framingham)+ geom_point(mapping = aes(x= TIME, y = SYSBP))

###Diastolic Blood Pressure###
ggplot(data= framingham)+ geom_point(mapping = aes(x= TIME, y = DIABP))+
  facet_wrap(~SEX, nrow =1)

ggplot(data = framingham)+
geom_bar(mapping = aes(x= PERIOD, fill = PREVCHD))

